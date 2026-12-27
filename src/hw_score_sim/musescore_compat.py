"""Complete MuseScore (.mscx/.mscz) & MusicXML (.musicxml/.mxl) parser and exporter.

Supports MuseScore 3 & 4 XML and MusicXML Partwise 3.1/4.0 with full notation:
- Multi-voice polyphony (voices 1..4 per staff), opposing stems & collision nudges
- Ties & Slurs (intra-measure and cross-measure spans)
- Tuplets (triplets, quintuplets, etc.)
- Articulations & Ornaments (staccato, accent, tenuto, fermata, trill, grace notes)
- Dynamics, Hairpins (crescendo/diminuendo), Tempo text, Under-staff Lyrics
- Mid-measure & mid-piece clef/key/time changes (including 8vb/8va clefs)
- Double sharps/flats, courtesy accidentals, multi-bar rests, volta repeat brackets
- MusicXML 3.1 export helper for per-system ground-truth targets
"""

from __future__ import annotations

import copy
import functools
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Musical Constants
# ---------------------------------------------------------------------------

DURATION_BEATS: Dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}

# Diatonic step of bottom staff line (step 0) relative to C0 = 0
# (C0=0, D0=1, ..., C4=28, E4=30, G4=32, B4=34, F5=38)
CLEF_BOTTOM_DIATONIC: Dict[str, int] = {
    "G-1": 32,      # G4 on line 1 (French violin clef)
    "G-2": 30,      # E4 on line 1 (G4 on line 2)
    "G-2-8vb": 23,  # E3 on line 1 (treble 8vb)
    "G-2-8va": 37,  # E5 on line 1 (treble 8va)
    "G-2-15mb": 16,  # E2 on line 1 (treble 15mb)
    "G-2-15ma": 44,  # E6 on line 1 (treble 15ma)
    "G-3": 28,      # C4 on line 1 (G4 on line 3)
    "G-4": 26,      # A3 on line 1 (G4 on line 4)
    "G-5": 24,      # F3 on line 1 (G4 on line 5)
    "F-1": 24,      # F3 on line 1
    "F-2": 22,      # D3 on line 1 (F3 on line 2)
    "F-3": 20,      # B2 on line 1 (F3 on line 3, baritone F clef)
    "F-4": 18,      # G2 on line 1 (F3 on line 4)
    "F-4-8vb": 11,  # G1 on line 1 (bass 8vb)
    "F-4-8va": 25,  # G3 on line 1 (bass 8va)
    "F-4-15mb": 4,  # G0 on line 1 (bass 15mb)
    "F-4-15ma": 32,  # G4 on line 1 (bass 15ma)
    "F-5": 16,      # E2 on line 1 (F3 on line 5, sub-bass clef)
    "C-1": 28,      # C4 on line 1 (soprano clef)
    "C-2": 26,      # A3 on line 1 (C4 on line 2, mezzo-soprano clef)
    "C-3": 24,      # F3 on line 1 (C4 on line 3, alto clef)
    "C-3-8vb": 17,  # F2 on line 1 (alto 8vb)
    "C-3-8va": 31,  # F4 on line 1 (alto 8va)
    "C-3-15mb": 10,  # F1 on line 1 (alto 15mb)
    "C-3-15ma": 38,  # F5 on line 1 (alto 15ma)
    "C-4": 22,      # D3 on line 1 (C4 on line 4, tenor clef)
    "C-5": 20,      # B2 on line 1 (C4 on line 5, baritone C clef)
    "percussion-1": 30,  # Neutral percussion clef (uses treble display-step convention)
    "percussion-2": 30,
    "percussion-3": 30,
    "percussion-4": 30,
    "percussion-5": 30,
    "P-2": 30,
    "clef-p-2": 30,
    "T-2": 30,
    "T-4": 30,
    "T-5": 30,
    "T-6": 30,
    "T-7": 30,
    "T-8": 30,
    "none": 30,
}

LETTER_TO_DIATONIC: Dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}

DIATONIC_TO_LETTER: Tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
NATURAL_SEMITONES: Tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)

# Key signature staff steps (relative to bottom line = 0)
SHARP_STEPS_BY_CLEF: Dict[str, Tuple[int, ...]] = {
    "G-1": (6, 3, 7, 4, 1, 5, 2),
    "G-2": (8, 5, 9, 6, 3, 7, 4),  # F5 C5 G5 D5 A4 E5 B4
    "G-3": (3, 7, 4, 8, 5, 2, 6),
    "G-4": (5, 2, 6, 3, 7, 4, 1),
    "G-5": (7, 4, 8, 5, 2, 6, 3),
    "F-1": (7, 4, 8, 5, 2, 6, 3),
    "F-2": (2, 6, 3, 7, 4, 8, 5),
    "F-3": (4, 1, 5, 2, 6, 3, 7),  # F3 C3 G3 D3 A3 E3 B3
    "F-4": (6, 3, 7, 4, 1, 5, 2),  # F3 C3 G3 D3 A2 E3 B2
    "F-5": (8, 5, 9, 6, 3, 7, 4),
    "C-1": (3, 7, 4, 8, 5, 2, 6),  # F4 C5 G4 D5 A4 E4 B4
    "C-2": (5, 2, 6, 3, 7, 4, 1),  # F4 C4 G4 D4 A4 E4 B3
    "C-3": (7, 4, 8, 5, 2, 6, 3),
    "C-4": (2, 6, 3, 7, 4, 8, 5),
    "C-5": (4, 1, 5, 2, 6, 3, 7),
}

FLAT_STEPS_BY_CLEF: Dict[str, Tuple[int, ...]] = {
    "G-1": (2, 5, 1, 4, 0, 3, -1),
    "G-2": (4, 7, 3, 6, 2, 5, 1),  # B4 E5 A4 D5 G4 C5 F4
    "G-3": (6, 2, 5, 1, 4, 0, 3),
    "G-4": (8, 4, 7, 3, 6, 2, 5),
    "G-5": (3, 6, 2, 5, 1, 4, 0),
    "F-1": (3, 6, 2, 5, 1, 4, 0),
    "F-2": (5, 8, 4, 7, 3, 6, 2),
    "F-3": (7, 3, 6, 2, 5, 1, 4),  # B3 E3 A3 D3 G3 C3 F3
    "F-4": (2, 5, 1, 4, 0, 3, -1),  # B2 E3 A2 D3 G2 C3 F2
    "F-5": (4, 7, 3, 6, 2, 5, 1),
    "C-1": (6, 2, 5, 1, 4, 0, 3),  # B4 E4 A4 D4 G4 C4 F4
    "C-2": (8, 4, 7, 3, 6, 2, 5),  # B4 E4 A4 D4 G4 C4 F4
    "C-3": (3, 6, 2, 5, 1, 4, 0),
    "C-4": (5, 8, 4, 7, 3, 6, 2),
    "C-5": (7, 3, 6, 2, 5, 1, 4),
}


# ---------------------------------------------------------------------------
# Score Data Model
# ---------------------------------------------------------------------------


@dataclass
class NoteEvent:
    """Single note or chord at a rhythmic position."""

    staff_steps: List[int]  # sorted low-to-high, 0 = bottom staff line, 8 = top line
    accidentals: List[Optional[str]]  # 'sharp', 'flat', 'natural', 'double_sharp', 'double_flat', None
    duration_kind: str  # 'whole', 'half', 'quarter', 'eighth', '16th', '32nd'
    dots: int = 0
    beat_offset: float = 0.0
    beam_group: Optional[int] = None
    stem_dir: Optional[int] = None  # +1 up, -1 down, None = auto
    voice: int = 1
    is_grace: bool = False
    grace_slash: bool = False
    courtesy_accidentals: List[bool] = field(default_factory=list)
    articulations: List[str] = field(default_factory=list)
    tie_starts: List[bool] = field(default_factory=list)
    tie_stops: List[bool] = field(default_factory=list)
    slur_starts: List[int] = field(default_factory=list)
    slur_stops: List[int] = field(default_factory=list)
    tuplet_id: Optional[int] = None
    tuplet_actual: Optional[int] = None
    tuplet_normal: Optional[int] = None
    tuplet_pos: Optional[str] = None  # 'start', 'middle', 'stop'
    lyrics: List[Tuple[int, str]] = field(default_factory=list)  # (verse_index, text)
    x_nudge_sp: float = 0.0
    head_x_nudges_sp: List[float] = field(default_factory=list)
    pitches_info: List[Tuple[str, int, Union[int, float]]] = field(default_factory=list)
    noteheads: List[Optional[str]] = field(default_factory=list)  # 'x', 'circle-x', 'diamond', 'slash', 'normal', None
    unpitched: bool = False
    strings: List[Optional[int]] = field(default_factory=list)
    frets: List[Optional[int]] = field(default_factory=list)
    hopo_starts: List[Tuple[int, str]] = field(default_factory=list)
    hopo_stops: List[int] = field(default_factory=list)
    bends: List[Optional[Tuple[float, bool, bool]]] = field(default_factory=list)
    is_cue: bool = False
    sticking: Optional[str] = None
    fingerings: List[str] = field(default_factory=list)
    lyric_extends: List[Tuple[int, str]] = field(default_factory=list)  # (verse_index, 'start'|'stop'|'continue')
    explicit_beam: bool = False
    xstaff_beam_id: Optional[str] = None
    lyric_syllabics: Dict[int, str] = field(default_factory=dict)  # verse_index -> 'single'|'begin'|'middle'|'end'

    @property
    def beats(self) -> float:
        if self.is_grace:
            return 0.0
        base = DURATION_BEATS.get(self.duration_kind, 1.0)
        mult = 1.0
        add = 0.5
        for _ in range(self.dots):
            mult += add
            add *= 0.5
        dur = base * mult
        if self.tuplet_actual and self.tuplet_normal and self.tuplet_actual > 0:
            dur = dur * (float(self.tuplet_normal) / float(self.tuplet_actual))
        return dur


@dataclass
class RestEvent:
    """Rest at a rhythmic position."""

    duration_kind: str  # 'whole', 'half', 'quarter', 'eighth', '16th', '32nd'
    dots: int = 0
    beat_offset: float = 0.0
    is_measure_rest: bool = False
    voice: int = 1
    multi_measure_count: int = 0
    articulations: List[str] = field(default_factory=list)
    tuplet_id: Optional[int] = None
    tuplet_actual: Optional[int] = None
    tuplet_normal: Optional[int] = None
    tuplet_pos: Optional[str] = None
    is_cue: bool = False
    hidden: bool = False

    @property
    def beats(self) -> float:
        base = DURATION_BEATS.get(self.duration_kind, 1.0)
        mult = 1.0
        add = 0.5
        for _ in range(self.dots):
            mult += add
            add *= 0.5
        dur = base * mult
        if self.tuplet_actual and self.tuplet_normal and self.tuplet_actual > 0:
            dur = dur * (float(self.tuplet_normal) / float(self.tuplet_actual))
        return dur


ScoreEvent = Union[NoteEvent, RestEvent]


@dataclass
class DynamicEvent:
    """Dynamic marking (p, pp, mp, mf, f, ff, sfz, fp, etc.) at a beat offset."""

    beat_offset: float
    text: str
    placement: str = "below"


@dataclass
class HairpinSpan:
    """Crescendo (<) or diminuendo (>) wedge spanning across beats/measures."""

    kind: str  # 'crescendo' or 'diminuendo'
    start_measure: int
    start_beat: float
    end_measure: int
    end_beat: float
    placement: str = "below"


@dataclass
class OttavaSpan:
    """Octave shift (8va / 8vb / 15ma / 15mb) spanning across beats/measures."""

    kind: str  # MusicXML octave-shift type: 'down' (8va) or 'up' (8vb)
    size: int = 8  # 8 or 15
    start_measure: int = 0
    start_beat: float = 0.0
    end_measure: int = 0
    end_beat: float = 0.0
    placement: str = "above"


@dataclass
class PedalSpan:
    """Piano pedal span (sustain / sostenuto / una-corda) across beats/measures."""

    kind: str  # 'sustain', 'sostenuto', 'una-corda'
    start_measure: int
    start_beat: float
    end_measure: int
    end_beat: float
    line: bool = True
    sign: bool = True
    placement: str = "below"
    text: Optional[str] = None


@dataclass
class TempoEvent:
    """Tempo or expression text above or below the staff."""

    beat_offset: float
    text: str
    placement: str = "above"
    kind: str = "tempo"  # 'tempo', 'words', 'other'
    font_style: Optional[str] = None
    font_weight: Optional[str] = None


@dataclass
class ChordFrame:
    """Guitar/fretted chord diagram (<frame>) attached to a HarmonyEvent."""

    strings: int = 6
    frets: int = 4
    first_fret: int = 1
    notes: List[Tuple[int, int, Optional[str]]] = field(default_factory=list)  # (string, fret, barre_type)


@dataclass
class HarmonyEvent:
    """Chord symbol (<harmony>) at a beat offset."""

    beat_offset: float
    text: str
    root_step: str = ""
    root_alter: int = 0
    kind: str = ""
    kind_text: str = ""
    bass_step: str = ""
    bass_alter: int = 0
    placement: str = "above"
    degrees: List[Tuple[str, int, str]] = field(default_factory=list)
    frame: Optional[ChordFrame] = None
    kind_use_symbols: bool = False
    parentheses: bool = False


@dataclass
class RehearsalEvent:
    """Rehearsal mark (<rehearsal>) at a beat offset."""

    beat_offset: float
    text: str
    enclosure: str = "rectangle"  # 'rectangle', 'square', 'circle', 'oval', 'none', 'auto'
    placement: str = "above"


@dataclass
class FiguredBassEvent:
    """Figured bass stack (<figured-bass>) at a beat offset."""

    beat_offset: float
    figures: List[str] = field(default_factory=list)
    extend: bool = False
    placement: str = "below"
    parentheses: bool = False


@dataclass
class MidMeasureChange:
    """Mid-measure clef, key signature, or time signature change."""

    beat_offset: float
    kind: str  # 'clef', 'key', 'time'
    value: Any


@dataclass
class VoltaBracket:
    """First/second ending (volta) repeat bracket."""

    text: str  # e.g. '1.', '2.'
    start_measure: int
    end_measure: int
    closed_right: bool = True
    number: str = "1"


@dataclass
class TieSlurSpan:
    """Resolved tie or slur connecting two NoteEvents on a staff."""

    kind: str  # 'tie' or 'slur'
    span_id: int
    voice: int
    start_measure: int
    start_event_idx: int
    start_step: int
    end_measure: int
    end_event_idx: int
    end_step: int


@dataclass
class NavigationEvent:
    """Dedicated navigation symbol (Segno / Coda) at a beat offset."""

    beat_offset: float
    kind: str  # 'segno' or 'coda'
    placement: str = "above"


@dataclass
class TremoloSpan:
    """Two-note alternating tremolo connecting two consecutive NoteEvents."""

    start_measure: int
    start_event_idx: int
    end_measure: int
    end_event_idx: int
    marks: int = 3
    voice: int = 1


@dataclass
class TrillLineSpan:
    """Horizontal wavy trill extension line (<wavy-line>) across beats/measures."""

    start_measure: int
    start_beat: float
    end_measure: int
    end_beat: float
    placement: str = "above"


@dataclass
class GlissandoSpan:
    """Glissando or slide connecting two NoteEvents."""

    start_measure: int
    start_event_idx: int
    start_step: int
    end_measure: int
    end_event_idx: int
    end_step: int
    line_type: str = "wavy"  # 'wavy' or 'solid'
    text: str = ""
    voice: int = 1


@dataclass
class MeasureData:
    """One measure within a single staff."""

    number: int
    clef: str = "G-2"
    key_fifths: int = 0
    time_sig: Tuple[int, int] = (4, 4)
    time_symbol: Optional[str] = None
    clef_change: bool = False
    key_change: bool = False
    time_change: bool = False
    barline: str = "single"  # 'single', 'double', 'final', 'repeat_right', 'repeat_left'
    events: List[ScoreEvent] = field(default_factory=list)
    left_barline: str = "none"  # 'none', 'repeat_left'
    multi_bar_rest: int = 0
    mid_changes: List[MidMeasureChange] = field(default_factory=list)
    dynamics: List[DynamicEvent] = field(default_factory=list)
    tempos: List[TempoEvent] = field(default_factory=list)
    harmonies: List[HarmonyEvent] = field(default_factory=list)
    rehearsals: List[RehearsalEvent] = field(default_factory=list)
    figured_bass: List[FiguredBassEvent] = field(default_factory=list)
    navigations: List[NavigationEvent] = field(default_factory=list)
    measure_repeat: int = 0  # 0 = none, 1 = 1-bar ditto (%), 2 = 2-bar ditto (//), 4 = 4-bar ditto
    volta: Optional[VoltaBracket] = None
    voices_present: List[int] = field(default_factory=lambda: [1])
    staff_lines: int = 5  # 1..8 lines (e.g. 1-line snare, 2-4 line percussion/bass, 5-line standard, 6..8-line TAB)
    transpose: Optional[Tuple[int, int, int]] = None  # (diatonic, chromatic, octave_change)
    inst_change: Optional[str] = None
    start_clef: Optional[str] = None
    slash_style: bool = False
    slash_use_stems: bool = False
    staff_hidden: bool = False
    implicit: bool = False


@dataclass
class PartData:
    """One notated staff (e.g. Soprano, Piano RH, Piano LH)."""

    name: str
    staff_index: int
    measures: List[MeasureData] = field(default_factory=list)
    brace_group: Optional[int] = None
    bracket_group: Optional[int] = None
    barline_group: Optional[int] = None
    hairpins: List[HairpinSpan] = field(default_factory=list)
    ottavas: List[OttavaSpan] = field(default_factory=list)
    pedals: List[PedalSpan] = field(default_factory=list)
    slurs: List[TieSlurSpan] = field(default_factory=list)
    ties: List[TieSlurSpan] = field(default_factory=list)
    tremolo_spans: List[TremoloSpan] = field(default_factory=list)
    trill_lines: List[TrillLineSpan] = field(default_factory=list)
    glissandos: List[GlissandoSpan] = field(default_factory=list)
    staff_lines: int = 5
    staff_tunings: List[Tuple[int, str, int, int]] = field(default_factory=list)
    abbreviation: str = ""
    raw_part_name: Optional[str] = None
    source_part_id: Optional[str] = None


@dataclass
class ScoreCredit:
    """Score credit / title block (<credit>) metadata."""

    text: str
    credit_type: Optional[str] = None
    page: Optional[int] = None
    default_x: Optional[float] = None
    default_y: Optional[float] = None
    justify: Optional[str] = None
    halign: Optional[str] = None
    valign: Optional[str] = None
    font_style: Optional[str] = None
    font_weight: Optional[str] = None
    font_size: Optional[Union[float, str]] = None


@dataclass
class ParsedScore:
    """Normalized multi-staff score extracted from MusicXML or MuseScore XML."""

    title: str
    source_path: str
    parts: List[PartData] = field(default_factory=list)
    hide_empty_staves: bool = False
    work_title: Optional[str] = None
    work_number: Optional[str] = None
    movement_title: Optional[str] = None
    movement_number: Optional[str] = None
    creators: List[Tuple[str, str]] = field(default_factory=list)
    rights: List[str] = field(default_factory=list)
    credits: List[ScoreCredit] = field(default_factory=list)

    @property
    def num_measures(self) -> int:
        if not self.parts:
            return 0
        return max((len(p.measures) for p in self.parts), default=0)


# ---------------------------------------------------------------------------
# Normalization & Musical Helpers
# ---------------------------------------------------------------------------


def base_clef_code(clef: str) -> str:
    """Return base clef ('G-2', 'F-4', 'C-3', 'C-4', 'percussion-2', 'T-6') stripping octave suffixes."""
    c = (clef or "G-2").strip()
    for suf in ("-15mb", "-15ma", "-8vb", "-8va"):
        if c.endswith(suf):
            c = c[: -len(suf)]
            break
    if c.lower() in ("clef-p-2", "p-2"):
        return "percussion-2"
    if c.lower() in ("none", "clef-none", "n-0"):
        return "none"
    return c


def clef_octave_shift(clef: str) -> int:
    """Return -2 for 15mb, +2 for 15ma, -1 for 8vb, +1 for 8va, else 0."""
    if clef.endswith("-15mb"):
        return -2
    if clef.endswith("-15ma"):
        return 2
    if clef.endswith("-8vb"):
        return -1
    if clef.endswith("-8va"):
        return 1
    return 0


def _normalize_duration_kind(raw: Optional[str]) -> str:
    if not raw:
        return "quarter"
    k = raw.strip().lower()
    mapping = {
        "breve": "breve",
        "long": "breve",
        "whole": "whole",
        "half": "half",
        "quarter": "quarter",
        "eighth": "eighth",
        "8th": "eighth",
        "16th": "16th",
        "sixteenth": "16th",
        "32nd": "32nd",
        "64th": "64th",
        "128th": "128th",
        "measure": "whole",
    }
    return mapping.get(k, "quarter")


def _normalize_accidental(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    k = raw.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "sharp": "sharp",
        "flat": "flat",
        "natural": "natural",
        "double_sharp": "double_sharp",
        "double_flat": "double_flat",
        "sharp_sharp": "double_sharp",
        "flat_flat": "double_flat",
        "sharp2": "double_sharp",
        "flat2": "double_flat",
        "quarter_sharp": "quarter_sharp",
        "quarter_flat": "quarter_flat",
        "three_quarters_sharp": "three_quarters_sharp",
        "three_quarters_flat": "three_quarters_flat",
        "slash_quarter_sharp": "quarter_sharp",
        "accidentalsharp": "sharp",
        "accidentalflat": "flat",
        "accidentalnatural": "natural",
        "accidentaldoublesharp": "double_sharp",
        "accidentaldoubleflat": "double_flat",
        "accidentalsharp2": "double_sharp",
        "accidentalflat2": "double_flat",
        "accidentalquartertonesharpstein": "quarter_sharp",
        "accidentalquartertoneflatstein": "quarter_flat",
        "accidentalthreequartertonessharpstein": "three_quarters_sharp",
        "accidentalthreequartertonesflatstein": "three_quarters_flat",
    }
    return mapping.get(k)


def _diatonic_to_staff_step(letter: str, octave: int, clef: str) -> int:
    diatonic = octave * 7 + LETTER_TO_DIATONIC.get(letter.upper(), 0)
    bottom = CLEF_BOTTOM_DIATONIC.get(clef, CLEF_BOTTOM_DIATONIC.get(base_clef_code(clef), 30))
    return diatonic - bottom


def _staff_step_to_letter_octave(step: int, clef: str) -> Tuple[str, int]:
    bottom = CLEF_BOTTOM_DIATONIC.get(clef, CLEF_BOTTOM_DIATONIC.get(base_clef_code(clef), 30))
    diatonic = bottom + step
    octave = diatonic // 7
    letter = DIATONIC_TO_LETTER[diatonic % 7]
    return letter, octave


def _ottava_step_delta(ottavas: Sequence[OttavaSpan], m_idx: int, beat: float) -> int:
    """Return visual diatonic staff-step shift for active OttavaSpans at (m_idx, beat).

    MusicXML / MuseScore standard engraving:
      - type='down', size=8  (8va)  -> -7  (drawn 1 octave lower than sounding pitch)
      - type='down', size=15 (15ma) -> -14 (drawn 2 octaves lower than sounding pitch)
      - type='up',   size=8  (8vb)  -> +7  (drawn 1 octave higher than sounding pitch)
      - type='up',   size=15 (15mb) -> +14 (drawn 2 octaves higher than sounding pitch)
    """
    if not ottavas:
        return 0
    eps = 1e-4
    delta = 0
    for ot in ottavas:
        after_start = (m_idx > ot.start_measure) or (
            m_idx == ot.start_measure and beat >= ot.start_beat - eps
        )
        before_end = (m_idx < ot.end_measure) or (
            m_idx == ot.end_measure and beat < ot.end_beat - eps
        )
        if after_start and before_end:
            octaves = max(1, (int(ot.size or 8) - 1) // 7)
            if ot.kind == "down":
                delta -= 7 * octaves
            elif ot.kind == "up":
                delta += 7 * octaves
    return delta


def _apply_ottava_visual_transposition(
    measures: Sequence[MeasureData],
    ottavas: Sequence[OttavaSpan],
    glissandos: Sequence[GlissandoSpan] = (),
) -> None:
    """Apply active <octave-shift> visual diatonic transposition to pitched NoteEvent.staff_steps.

    Sounding pitches in NoteEvent.pitches_info are preserved untouched for lossless MusicXML export.
    """
    if not ottavas:
        return
    shifted_by_ev: Dict[Tuple[int, int], int] = {}
    for m_idx, md in enumerate(measures):
        for ev_idx, ev in enumerate(md.events):
            if isinstance(ev, NoteEvent) and not getattr(ev, "unpitched", False) and ev.staff_steps:
                delta = _ottava_step_delta(ottavas, m_idx, float(ev.beat_offset))
                if delta != 0:
                    ev.staff_steps = [s + delta for s in ev.staff_steps]
                    shifted_by_ev[(m_idx, ev_idx)] = delta
    for gl in glissandos:
        d_start = shifted_by_ev.get((gl.start_measure, gl.start_event_idx), 0)
        if d_start:
            gl.start_step += d_start
        d_end = shifted_by_ev.get((gl.end_measure, gl.end_event_idx), 0)
        if d_end:
            gl.end_step += d_end


def _mscx_pitch_tpc_to_letter_octave_alter(pitch: int, tpc: Optional[int]) -> Tuple[str, int, int]:
    """Convert MuseScore MIDI pitch + tonal pitch class (tpc) to (letter, octave, alter)."""
    letters = ("C", "D", "E", "F", "G", "A", "B")
    if tpc is not None:
        fifths = tpc - 14
        letter_idx = (fifths * 4) % 7
        alter = (fifths + 1) // 7
        nat_semi = NATURAL_SEMITONES[letter_idx]
        octave = int(round((pitch - alter - nat_semi) / 12.0)) - 1
        return letters[letter_idx], octave, alter
    pc_map = [
        ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
        ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
    ]
    letter, alter = pc_map[pitch % 12]
    octave = (pitch // 12) - 1
    return letter, octave, alter


def _strip_xml_tags(text: str) -> str:
    """Clean MuseScore rich-text markup (<sym>...</sym>, <b>, etc.) into readable text."""
    if not text:
        return ""
    s = re.sub(r"<sym>metNoteQuarterUp</sym>", "q", text)
    s = re.sub(r"<sym>metNoteHalfUp</sym>", "h", s)
    s = re.sub(r"<sym>metNote8thUp</sym>", "e", s)
    s = re.sub(r"<sym>metAugmentationDot</sym>", ".", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_fraction_beats(frac_str: Optional[str]) -> float:
    """Parse MuseScore fraction like '1/4' or '-3/8' into quarter-note beats."""
    if not frac_str:
        return 0.0
    s = frac_str.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            return 4.0 * float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            return 0.0
    try:
        return 4.0 * float(s)
    except ValueError:
        return 0.0


def _assign_auto_beams(events: List[ScoreEvent], time_sig: Tuple[int, int]) -> None:
    """Assign beat-grouped beam_group IDs per voice to beamable NoteEvents lacking explicit beams."""
    voices = sorted({getattr(e, "voice", 1) for e in events})
    num, den = time_sig
    if den == 8 and num in (6, 9, 12):
        group_beats = 1.5
    elif den == 2:
        group_beats = 2.0
    else:
        group_beats = 1.0

    beamable = {"eighth", "16th", "32nd", "64th", "128th"}
    existing_ids = [
        e.beam_group
        for e in events
        if isinstance(e, NoteEvent) and e.beam_group is not None
    ]
    next_group_id = (max(existing_ids) + 1) if existing_ids else 0

    for v in voices:
        v_events = [e for e in events if getattr(e, "voice", 1) == v]
        if any(isinstance(e, NoteEvent) and e.beam_group is not None for e in v_events):
            continue

        run: List[NoteEvent] = []
        run_bucket: Optional[int] = None

        def flush() -> None:
            nonlocal next_group_id, run
            if len(run) >= 2:
                for ev in run:
                    ev.beam_group = next_group_id
                next_group_id += 1
            run = []

        for ev in v_events:
            if isinstance(ev, NoteEvent) and not ev.is_grace and ev.duration_kind in beamable:
                bucket = int(math.floor((ev.beat_offset + 1e-4) / group_beats))
                if run_bucket is not None and bucket != run_bucket:
                    flush()
                run_bucket = bucket
                run.append(ev)
            else:
                if isinstance(ev, NoteEvent) and ev.is_grace:
                    continue
                flush()
                run_bucket = None
        flush()


def resolve_polyphony_and_collisions(meas: MeasureData) -> None:
    """Resolve multi-voice stem directions and horizontal collision nudges for a measure.

    - When >= 2 voices have notes in a measure, odd voices (1, 3) get stems up (+1)
      and even voices (2, 4) get stems down (-1) unless explicitly set.
    - Within each chord, adjacent seconds (step diff <= 1) get alternating notehead
      x-nudges on the opposite side of the stem.
    - Across simultaneous voices at the same beat_offset, close/colliding noteheads
      (within <= 1 staff step or crossing) receive an x_nudge_sp so they never overlap.
    """
    note_voices = sorted(
        {ev.voice for ev in meas.events if isinstance(ev, NoteEvent) and not ev.is_grace}
    )
    all_voices = sorted({getattr(ev, "voice", 1) for ev in meas.events}) or [1]
    meas.voices_present = all_voices
    is_poly = len(note_voices) >= 2

    # 1. Assign opposing stem directions in polyphonic measures
    if is_poly:
        for ev in meas.events:
            if isinstance(ev, NoteEvent) and not ev.is_grace and ev.stem_dir is None:
                ev.stem_dir = 1 if (ev.voice % 2 == 1) else -1

    # 2. Within-chord seconds collision nudge
    for ev in meas.events:
        if not isinstance(ev, NoteEvent):
            continue
        n_heads = len(ev.staff_steps)
        nudges = [0.0] * n_heads
        if n_heads >= 2:
            sdir = ev.stem_dir
            if sdir is None:
                avg_step = sum(ev.staff_steps) / float(n_heads)
                sdir = -1 if avg_step >= 4.0 else 1
            if sdir == 1:
                # Stem up (right side): scan bottom-to-top, push upper note of a 2nd to the right
                for i in range(1, n_heads):
                    if ev.staff_steps[i] - ev.staff_steps[i - 1] <= 1 and nudges[i - 1] == 0.0:
                        nudges[i] = 1.05
            else:
                # Stem down (left side): scan top-to-bottom, push lower note of a 2nd to the left
                for i in range(n_heads - 2, -1, -1):
                    if ev.staff_steps[i + 1] - ev.staff_steps[i] <= 1 and nudges[i + 1] == 0.0:
                        nudges[i] = -1.05
        ev.head_x_nudges_sp = nudges

    # 3. Cross-voice simultaneous beat collision nudges
    if is_poly:
        by_beat: Dict[int, List[NoteEvent]] = {}
        for ev in meas.events:
            if isinstance(ev, NoteEvent) and not ev.is_grace:
                key = int(round(ev.beat_offset * 96.0))
                by_beat.setdefault(key, []).append(ev)

        for beat_notes in by_beat.values():
            if len(beat_notes) < 2:
                continue
            beat_notes.sort(key=lambda e: e.voice)
            v1 = beat_notes[0]
            for v_other in beat_notes[1:]:
                if not v1.staff_steps or not v_other.staff_steps:
                    continue
                min_dist = min(
                    abs(s1 - s2) for s1 in v1.staff_steps for s2 in v_other.staff_steps
                )
                # Unison (0) with different durations, or 2nd (1), or voice crossing
                crossed = max(v_other.staff_steps) > min(v1.staff_steps)
                diff_head_shape = (v1.duration_kind in ("whole", "half")) != (
                    v_other.duration_kind in ("whole", "half")
                )
                if min_dist == 1 or crossed or (min_dist == 0 and diff_head_shape):
                    v_other.x_nudge_sp = 1.15


def _resolve_part_ties_and_slurs(part: PartData) -> None:
    """Resolve tie_starts/tie_stops and slur_starts/slur_stops into TieSlurSpan lists."""
    open_ties: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (voice, step) -> (m_idx, ev_idx)
    open_slurs: Dict[Tuple[int, int], Tuple[int, int, int]] = {}  # (voice, slur_id) -> (m_idx, ev_idx, step)
    ties: List[TieSlurSpan] = []
    slurs: List[TieSlurSpan] = []
    tie_counter = 1

    for m_idx, meas in enumerate(part.measures):
        for ev_idx, ev in enumerate(meas.events):
            if not isinstance(ev, NoteEvent):
                continue
            # Resolve tie stops first (so chained ties close then reopen cleanly)
            for h_i, step in enumerate(ev.staff_steps):
                is_stop = h_i < len(ev.tie_stops) and ev.tie_stops[h_i]
                if is_stop and (ev.voice, step) in open_ties:
                    sm, se = open_ties.pop((ev.voice, step))
                    ties.append(
                        TieSlurSpan(
                            kind="tie",
                            span_id=tie_counter,
                            voice=ev.voice,
                            start_measure=sm,
                            start_event_idx=se,
                            start_step=step,
                            end_measure=m_idx,
                            end_event_idx=ev_idx,
                            end_step=step,
                        )
                    )
                    tie_counter += 1
            for h_i, step in enumerate(ev.staff_steps):
                is_start = h_i < len(ev.tie_starts) and ev.tie_starts[h_i]
                if is_start:
                    open_ties[(ev.voice, step)] = (m_idx, ev_idx)

            # Resolve slurs
            rep_step = ev.staff_steps[-1] if (ev.stem_dir == -1) else ev.staff_steps[0]
            for sid in ev.slur_stops:
                key = (ev.voice, sid)
                if key not in open_slurs:
                    # Fallback match any voice with same slur_id
                    match = next((k for k in open_slurs if k[1] == sid), None)
                    key = match if match is not None else key
                if key in open_slurs:
                    sm, se, s_step = open_slurs.pop(key)
                    slurs.append(
                        TieSlurSpan(
                            kind="slur",
                            span_id=sid,
                            voice=ev.voice,
                            start_measure=sm,
                            start_event_idx=se,
                            start_step=s_step,
                            end_measure=m_idx,
                            end_event_idx=ev_idx,
                            end_step=rep_step,
                        )
                    )
            for sid in ev.slur_starts:
                open_slurs[(ev.voice, sid)] = (m_idx, ev_idx, rep_step)

    part.ties = ties
    part.slurs = slurs


# ---------------------------------------------------------------------------
# Direct MusicXML (.musicxml / .xml / .mxl) Parser (Full Feature Support)
# ---------------------------------------------------------------------------


def _mxml_clef_code(clef_el: ET.Element, staff_lines: int = 5) -> str:
    sign = (clef_el.findtext("sign") or "G").strip().upper()
    line_txt = (clef_el.findtext("line") or "").strip()
    if sign in ("NONE", "N"):
        return "none"
    if sign == "TAB":
        if line_txt == "2":
            return "T-2"
        if int(staff_lines) != 5:
            return f"T-{max(4, min(8, int(staff_lines)))}"
        if line_txt.isdigit() and 4 <= int(line_txt) <= 8:
            return f"T-{int(line_txt)}"
        return f"T-{max(4, min(8, int(staff_lines)))}"
    if sign in ("PERCUSSION", "PERC", "P"):
        try:
            line = int(line_txt) if line_txt else 2
        except ValueError:
            line = 2
        return f"percussion-{max(1, min(5, line))}"
    if not line_txt:
        line = 2 if sign == "G" else (4 if sign == "F" else 3)
    else:
        try:
            line = int(line_txt)
        except ValueError:
            line = 2
    base = f"{sign}-{line}"
    if base not in CLEF_BOTTOM_DIATONIC:
        if sign == "F":
            base = f"F-{max(1, min(5, line))}"
        elif sign == "C":
            base = f"C-{max(1, min(5, line))}"
        elif sign == "G":
            base = f"G-{max(1, min(5, line))}"
        else:
            base = "G-2"
    oct_txt = clef_el.findtext("clef-octave-change")
    if oct_txt:
        try:
            oct_ch = int(oct_txt.strip())
            if oct_ch <= -2 and f"{base}-15mb" in CLEF_BOTTOM_DIATONIC:
                return f"{base}-15mb"
            if oct_ch >= 2 and f"{base}-15ma" in CLEF_BOTTOM_DIATONIC:
                return f"{base}-15ma"
            if oct_ch < 0 and f"{base}-8vb" in CLEF_BOTTOM_DIATONIC:
                return f"{base}-8vb"
            if oct_ch > 0 and f"{base}-8va" in CLEF_BOTTOM_DIATONIC:
                return f"{base}-8va"
        except ValueError:
            pass
    return base


_METRONOME_UNIT_TO_SYM: Dict[str, str] = {
    "breve": "b",
    "whole": "w",
    "half": "h",
    "quarter": "q",
    "eighth": "e",
    "16th": "s",
    "32nd": "t",
    "64th": "x",
}

_TEMPO_WORDS_RE = re.compile(
    r"^\s*(?:\(\s*)?(?:a\s+tempo|in\s+tempo|alla\s+breve|"
    r"tempo(?:\s+(?:i+|primo|di\s+marcia|giusto|comodo|rubato|ordinario))?|"
    r"allegro|allegretto|andante|andantino|adagio|adagietto|largo|larghetto|lento|"
    r"presto|prestissimo|vivace|vivo|moderato|grave|maestoso|agitato|animato|"
    r"molto\s+(?:allegro|adagio|andante|tranquillo)|"
    r"rit\.?|ritard\.?(?:ando)?|rall\.?(?:entando)?|accel\.?(?:erando)?|"
    r"stringendo|allargando|slentando|meno\s+mosso|pi[uù]\s+mosso|rubato|"
    r"med\.?\s*(?:jazz|swing)|medium\s+(?:swing|jazz)|(?:slow|fast|bright)\s+(?:jazz|swing|ballad|bossa)|"
    r"swing|jazz|ballad|bossa|latin|waltz|funk|rock|shuffle|march|"
    r"langsam|m[äa]ssig|m[äa]ßig|bewegt|ruhig|lent|"
    r"ca\.?\s*\d+|\d+\s*bpm)\b",
    re.IGNORECASE,
)


def _beat_with_offset(el: ET.Element, beat_cursor: float, divisions: int) -> float:
    """Compute beat_offset adjusted by optional MusicXML <offset> child."""
    off_txt = el.findtext("offset")
    if off_txt:
        try:
            return max(0.0, beat_cursor + float(off_txt.strip()) / float(max(1, divisions)))
        except ValueError:
            pass
    return beat_cursor


def _opt_float(val: Optional[str]) -> Optional[float]:
    if not val or not val.strip():
        return None
    try:
        return float(val.strip())
    except ValueError:
        return None


def _is_tempo_words(text: str) -> bool:
    if not text:
        return False
    return bool(_METRONOME_EXPORT_RE.search(text) or _TEMPO_WORDS_RE.search(text))


def _parse_xml_root(xml_data: Union[bytes, str]) -> ET.Element:
    """Parse XML bytes or string while honoring BOM and declared ``encoding=...``."""
    if isinstance(xml_data, str):
        return ET.fromstring(xml_data)

    raw = bytes(xml_data)
    bom_enc: Optional[str] = None
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        bom_enc = "utf-32"
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        bom_enc = "utf-16"
    elif raw.startswith(b"\xef\xbb\xbf"):
        bom_enc = "utf-8-sig"

    if bom_enc is None:
        try:
            return ET.fromstring(raw)
        except ET.ParseError:
            pass

    decl_enc: Optional[str] = None
    if bom_enc is not None:
        text = raw.decode(bom_enc, errors="replace")
    else:
        head_ascii = raw[:512].decode("ascii", errors="ignore")
        m = re.search(r'<\?xml[^>]*\bencoding\s*=\s*["\']([^"\']+)["\']', head_ascii, flags=re.IGNORECASE)
        if m:
            decl_enc = m.group(1).strip()
        text = None
        for cand_enc in [c for c in (decl_enc, "utf-8", "latin-1") if c]:
            try:
                text = raw.decode(cand_enc)
                break
            except (LookupError, UnicodeDecodeError):
                continue
        if text is None:
            text = raw.decode("utf-8", errors="replace")

    text = re.sub(
        r'^(\s*<\?xml\b[^>]*?)\s+encoding\s*=\s*["\'][^"\']+["\']',
        r"\1",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    return ET.fromstring(text)


def _parse_musicxml_xml(xml_data: Union[bytes, str], source_path: str) -> ParsedScore:
    root = _parse_xml_root(xml_data)

    # Strip XML namespace if present
    if "}" in root.tag:
        for el in root.iter():
            if "}" in el.tag:
                el.tag = el.tag.split("}", 1)[1]

    work_title_raw = (root.findtext("work/work-title") or "").strip() or None
    work_number_raw = (root.findtext("work/work-number") or "").strip() or None
    movement_title_raw = (root.findtext("movement-title") or "").strip() or None
    movement_number_raw = (root.findtext("movement-number") or "").strip() or None
    title = work_title_raw or movement_title_raw or Path(source_path).stem

    creators: List[Tuple[str, str]] = []
    rights: List[str] = []
    hide_empty_staves = False
    ident_el = root.find("identification")
    if ident_el is not None:
        for cr_el in ident_el.findall("creator"):
            c_name = (cr_el.text or "").strip()
            if c_name:
                c_role = (cr_el.attrib.get("type") or "").strip()
                creators.append((c_role, c_name))
        for r_el in ident_el.findall("rights"):
            r_txt = (r_el.text or "").strip()
            if r_txt:
                rights.append(r_txt)
        for mf_el in ident_el.findall("miscellaneous/miscellaneous-field"):
            if (mf_el.attrib.get("name") or "").strip() == "hideEmptyStaves":
                if (mf_el.text or "").strip().lower() in ("1", "true", "yes"):
                    hide_empty_staves = True

    credits: List[ScoreCredit] = []
    for cr_el in root.findall("credit"):
        page_raw = (cr_el.attrib.get("page") or "").strip()
        try:
            page_num: Optional[int] = int(page_raw) if page_raw else None
        except ValueError:
            page_num = None
        ctype = (cr_el.findtext("credit-type") or "").strip() or None
        cw_list = cr_el.findall("credit-words")
        if cw_list:
            text_chunks: List[str] = []
            prev_y: Optional[str] = None
            for cw in cw_list:
                t_part = cw.text or ""
                cur_y = cw.attrib.get("default-y")
                if text_chunks and cur_y is not None and prev_y is not None and cur_y != prev_y:
                    text_chunks.append("\n" + t_part)
                else:
                    text_chunks.append(t_part)
                prev_y = cur_y
            c_text = "".join(text_chunks).strip()
            cw0 = cw_list[0]
            fs_raw = (cw0.attrib.get("font-size") or "").strip()
            fs_val: Optional[Union[float, str]] = None
            if fs_raw:
                try:
                    fs_val = float(fs_raw)
                except ValueError:
                    fs_val = fs_raw
            if c_text:
                credits.append(
                    ScoreCredit(
                        text=c_text,
                        credit_type=ctype,
                        page=page_num,
                        default_x=_opt_float(cw0.attrib.get("default-x")),
                        default_y=_opt_float(cw0.attrib.get("default-y")),
                        justify=(cw0.attrib.get("justify") or "").strip() or None,
                        halign=(cw0.attrib.get("halign") or "").strip() or None,
                        valign=(cw0.attrib.get("valign") or "").strip() or None,
                        font_style=(cw0.attrib.get("font-style") or "").strip() or None,
                        font_weight=(cw0.attrib.get("font-weight") or "").strip() or None,
                        font_size=fs_val,
                    )
                )

    # Parse part-list for names and brace/bracket/barline groups
    part_names: Dict[str, str] = {}
    part_abbrs: Dict[str, str] = {}
    part_brace_group: Dict[str, int] = {}
    part_bracket_group: Dict[str, int] = {}
    part_barline_group: Dict[str, int] = {}
    part_list = root.find("part-list")
    if part_list is not None:
        active_brace: Optional[int] = None
        active_bracket: Optional[int] = None
        active_barline_grp: Optional[int] = None
        brace_counter = 0
        bracket_counter = 0
        barline_grp_counter = 0
        for child in part_list:
            if child.tag == "part-group":
                ptype = child.attrib.get("type", "")
                sym = (child.findtext("group-symbol") or "").strip().lower()
                gbar = (child.findtext("group-barline") or "").strip().lower()
                if ptype == "start":
                    if sym == "brace":
                        active_brace = brace_counter
                        brace_counter += 1
                    elif sym in ("bracket", "square"):
                        active_bracket = bracket_counter
                        bracket_counter += 1
                    if gbar in ("yes", "mensurstrich"):
                        active_barline_grp = barline_grp_counter
                        barline_grp_counter += 1
                elif ptype == "stop":
                    active_brace = None
                    active_bracket = None
                    active_barline_grp = None
            elif child.tag == "score-part":
                pid = child.attrib.get("id", "")
                pname = (child.findtext("part-name") or "").strip() or pid.strip() or "Part"
                pabbr = (child.findtext("part-abbreviation") or "").strip()
                part_names[pid] = pname
                part_abbrs[pid] = pabbr
                if active_brace is not None:
                    part_brace_group[pid] = active_brace
                if active_bracket is not None:
                    part_bracket_group[pid] = active_bracket
                if active_barline_grp is not None:
                    part_barline_group[pid] = active_barline_grp

    xml_parts = root.findall("part")
    # Heuristic brace only if 2 single-staff parts represent a split keyboard grand staff
    if not part_brace_group and len(xml_parts) == 2:
        def _part_has_multistaff(pe: ET.Element) -> bool:
            return any(
                st.text and st.text.strip().isdigit() and int(st.text.strip()) >= 2
                for st in pe.findall(".//attributes/staves")
            )

        if not any(_part_has_multistaff(p) for p in xml_parts):
            names = [part_names.get(p.attrib.get("id", ""), "").lower() for p in xml_parts]
            kb_words = ("piano", "klavier", "pianoforte", "organ", "harpsichord", "clavecin", "cembalo", "keyboard", "harp")
            split_words = ("rh", "lh", "right", "left", "upper", "lower", "treble", "bass", "main", "mano", "staff", "hand")
            has_kb = any(any(w in n for w in kb_words) for n in names)
            both_compat = all(
                any(w in n for w in kb_words + split_words)
                or not n.strip()
                or n.strip() in ("p1", "p2", "part 1", "part 2")
                for n in names
            )
            if has_kb and both_compat:
                for p in xml_parts:
                    part_brace_group[p.attrib.get("id", "")] = 0

    parsed_parts: List[PartData] = []
    next_brace_id = (max(part_brace_group.values()) + 1) if part_brace_group else 10

    for p_el in xml_parts:
        pid = p_el.attrib.get("id", f"P{len(parsed_parts) + 1}")
        pname = part_names.get(pid, f"Part {len(parsed_parts) + 1}")
        pabbr = part_abbrs.get(pid, "")

        # Determine number of staves in this <part> (e.g. grand staff = 2)
        n_staves = 1
        for st_el in p_el.findall(".//attributes/staves"):
            if st_el.text:
                try:
                    n_staves = max(n_staves, int(st_el.text.strip()))
                except ValueError:
                    pass

        p_brace = part_brace_group.get(pid)
        p_bracket = part_bracket_group.get(pid)
        p_barline_grp = part_barline_group.get(pid)
        if n_staves >= 2 and p_brace is None:
            p_brace = next_brace_id
            next_brace_id += 1

        # Per-staff running state
        active_clef: Dict[int, str] = {
            s: ("F-4" if (n_staves >= 2 and s == 2) else "G-2") for s in range(1, n_staves + 1)
        }
        active_key: Dict[int, int] = {s: 0 for s in range(1, n_staves + 1)}
        active_ts: Dict[int, Tuple[int, int]] = {s: (4, 4) for s in range(1, n_staves + 1)}
        active_ts_sym: Dict[int, Optional[str]] = {s: None for s in range(1, n_staves + 1)}
        active_staff_lines: Dict[int, int] = {s: 5 for s in range(1, n_staves + 1)}
        active_staff_tunings: Dict[int, List[Tuple[int, str, int, int]]] = {s: [] for s in range(1, n_staves + 1)}
        staff_measures: Dict[int, List[MeasureData]] = {s: [] for s in range(1, n_staves + 1)}
        staff_hairpins: Dict[int, List[HairpinSpan]] = {s: [] for s in range(1, n_staves + 1)}
        staff_ottavas: Dict[int, List[OttavaSpan]] = {s: [] for s in range(1, n_staves + 1)}
        staff_pedals: Dict[int, List[PedalSpan]] = {s: [] for s in range(1, n_staves + 1)}
        staff_tremolo_spans: Dict[int, List[TremoloSpan]] = {s: [] for s in range(1, n_staves + 1)}
        staff_trill_lines: Dict[int, List[TrillLineSpan]] = {s: [] for s in range(1, n_staves + 1)}
        staff_glissandos: Dict[int, List[GlissandoSpan]] = {s: [] for s in range(1, n_staves + 1)}
        open_hairpins: Dict[Tuple[int, int], Tuple[str, int, float, str]] = {}  # (staff, num) -> (kind, m_idx, beat, placement)
        open_ottavas: Dict[Tuple[int, int], Tuple[str, int, int, float, str]] = {}  # (staff, num) -> (kind, size, m_idx, beat, placement)
        open_pedals: Dict[int, Tuple[str, int, float, bool, bool, str, Optional[str]]] = {}  # staff -> (kind, m_idx, beat, line, sign, placement, text)
        open_tremolos: Dict[Tuple[int, int], Tuple[int, int, int]] = {}  # (staff, voice) -> (m_idx, ev_idx, marks)
        open_trill_lines: Dict[Tuple[int, int], Tuple[int, float, str]] = {}  # (staff, num) -> (m_idx, beat, placement)
        open_glissandos: Dict[Tuple[int, int], Tuple[int, int, int, str, str, int]] = {}  # (staff, num) -> (m_idx, ev_idx, step, line_type, text, voice)
        open_volta: Dict[int, VoltaBracket] = {}
        active_measure_repeat: Dict[int, int] = {s: 0 for s in range(1, n_staves + 1)}
        active_slash: Dict[int, bool] = {s: False for s in range(1, n_staves + 1)}
        active_slash_use_stems: Dict[int, bool] = {s: False for s in range(1, n_staves + 1)}
        staff_has_unpitched: Dict[int, bool] = {s: False for s in range(1, n_staves + 1)}
        explicit_clef_seen: Dict[int, bool] = {s: False for s in range(1, n_staves + 1)}
        # Per-staff voice normalization map: (staff, raw_voice_id) -> normalized voice in 1..4
        staff_voice_map: Dict[Tuple[int, int], int] = {}

        divisions = 1
        xml_measures = p_el.findall("measure")

        for m_idx, m_el in enumerate(xml_measures):
            m_num_raw = m_el.attrib.get("number", str(m_idx + 1))
            is_implicit = (
                (m_el.attrib.get("implicit") or "").strip().lower() == "yes"
                or m_num_raw.strip() == "0"
            )
            try:
                m_num = int(re.sub(r"[^0-9]", "", m_num_raw) or (m_idx + 1))
            except ValueError:
                m_num = m_idx + 1

            clef_change = {s: False for s in range(1, n_staves + 1)}
            key_change = {s: False for s in range(1, n_staves + 1)}
            time_change = {s: False for s in range(1, n_staves + 1)}
            meas_start_clef = {s: active_clef[s] for s in range(1, n_staves + 1)}
            measure_staff_hidden = {s: False for s in range(1, n_staves + 1)}
            mid_changes: Dict[int, List[MidMeasureChange]] = {s: [] for s in range(1, n_staves + 1)}
            dynamics: Dict[int, List[DynamicEvent]] = {s: [] for s in range(1, n_staves + 1)}
            tempos: Dict[int, List[TempoEvent]] = {s: [] for s in range(1, n_staves + 1)}
            harmonies: Dict[int, List[HarmonyEvent]] = {s: [] for s in range(1, n_staves + 1)}
            rehearsals: Dict[int, List[RehearsalEvent]] = {s: [] for s in range(1, n_staves + 1)}
            figured_bass: Dict[int, List[FiguredBassEvent]] = {s: [] for s in range(1, n_staves + 1)}
            navigations: Dict[int, List[NavigationEvent]] = {s: [] for s in range(1, n_staves + 1)}
            measure_repeat = {s: active_measure_repeat[s] for s in range(1, n_staves + 1)}
            measure_transpose: Dict[int, Optional[Tuple[int, int, int]]] = {s: None for s in range(1, n_staves + 1)}
            measure_inst_change: Dict[int, Optional[str]] = {s: None for s in range(1, n_staves + 1)}
            events_by_staff: Dict[int, List[ScoreEvent]] = {s: [] for s in range(1, n_staves + 1)}
            multi_bar_rest = {s: 0 for s in range(1, n_staves + 1)}
            right_barline = "single"
            left_barline = "none"
            volta_for_measure: Dict[int, Optional[VoltaBracket]] = {s: None for s in range(1, n_staves + 1)}

            # Track last NoteEvent per (staff, voice) for <chord/> (regular vs grace)
            last_note: Dict[Tuple[int, int], NoteEvent] = {}
            last_grace_note: Dict[Tuple[int, int], NoteEvent] = {}
            # Track explicit beam groups per (staff, voice) and cross-staff per voice
            beam_open: Dict[Tuple[int, int], Optional[int]] = {}
            beam_open_by_voice: Dict[int, Optional[int]] = {}
            beam_members: Dict[int, List[Tuple[int, NoteEvent]]] = {}
            beam_counter = 0
            # Track active tuplets per (staff, voice): (tuplet_id, actual, normal, is_implicit)
            tuplet_active: Dict[Tuple[int, int], Optional[Tuple[int, int, int, bool]]] = {}
            tuplet_counter = 1

            beat_cursor = 0.0
            seen_any_note_or_rest = False

            for child in m_el:
                tag = child.tag

                if tag == "attributes":
                    div_txt = child.findtext("divisions")
                    if div_txt:
                        try:
                            divisions = max(1, int(float(div_txt.strip())))
                        except ValueError:
                            pass

                    # Key signature
                    key_el = child.find("key")
                    if key_el is not None:
                        f_txt = key_el.findtext("fifths")
                        if f_txt is not None:
                            try:
                                new_key = max(-7, min(7, int(f_txt.strip())))
                                k_staff_attr = key_el.attrib.get("number")
                                target_staves = (
                                    [int(k_staff_attr)] if (k_staff_attr and k_staff_attr.isdigit()) else list(range(1, n_staves + 1))
                                )
                                for s in target_staves:
                                    if s not in active_key:
                                        continue
                                    if seen_any_note_or_rest and beat_cursor > 1e-4:
                                        if new_key != active_key[s]:
                                            mid_changes[s].append(MidMeasureChange(beat_cursor, "key", new_key))
                                            active_key[s] = new_key
                                    else:
                                        if new_key != active_key[s]:
                                            key_change[s] = m_idx > 0
                                            active_key[s] = new_key
                            except ValueError:
                                pass

                    # Time signature
                    time_el = child.find("time")
                    if time_el is not None:
                        b_txt = time_el.findtext("beats")
                        bt_txt = time_el.findtext("beat-type")
                        raw_ts_sym = (time_el.attrib.get("symbol") or "").strip().lower()
                        new_ts_sym: Optional[str] = raw_ts_sym if raw_ts_sym in ("common", "cut") else None
                        if b_txt and bt_txt:
                            try:
                                new_ts = (int(b_txt.strip()), int(bt_txt.strip()))
                                for s in range(1, n_staves + 1):
                                    if seen_any_note_or_rest and beat_cursor > 1e-4:
                                        if new_ts != active_ts[s] or new_ts_sym != active_ts_sym[s]:
                                            mid_changes[s].append(
                                                MidMeasureChange(beat_cursor, "time", (new_ts[0], new_ts[1], new_ts_sym))
                                            )
                                            active_ts[s] = new_ts
                                            active_ts_sym[s] = new_ts_sym
                                    else:
                                        if new_ts != active_ts[s] or new_ts_sym != active_ts_sym[s]:
                                            time_change[s] = m_idx > 0
                                            active_ts[s] = new_ts
                                            active_ts_sym[s] = new_ts_sym
                            except ValueError:
                                pass

                    # Staff details (1..8 staff lines, print-object="no", and TAB staff-tuning)
                    for sd_el in child.findall("staff-details"):
                        sd_num = sd_el.attrib.get("number")
                        target_staves = (
                            [int(sd_num)] if (sd_num and sd_num.isdigit()) else list(range(1, n_staves + 1))
                        )
                        sd_po = (sd_el.attrib.get("print-object") or "").strip().lower()
                        if sd_po == "no":
                            for s in target_staves:
                                if s in measure_staff_hidden:
                                    measure_staff_hidden[s] = True
                        elif sd_po == "yes":
                            for s in target_staves:
                                if s in measure_staff_hidden:
                                    measure_staff_hidden[s] = False
                        sl_txt = sd_el.findtext("staff-lines")
                        if sl_txt:
                            try:
                                sl_val = max(1, min(8, int(sl_txt.strip())))
                                for s in target_staves:
                                    if s in active_staff_lines:
                                        active_staff_lines[s] = sl_val
                            except ValueError:
                                pass
                        tunings_parsed: List[Tuple[int, str, int, int]] = []
                        for st_t_el in sd_el.findall("staff-tuning"):
                            try:
                                t_line = int(st_t_el.attrib.get("line", str(len(tunings_parsed) + 1)) or (len(tunings_parsed) + 1))
                            except ValueError:
                                t_line = len(tunings_parsed) + 1
                            t_step = (st_t_el.findtext("tuning-step") or "").strip().upper()
                            t_alt_txt = (st_t_el.findtext("tuning-alter") or "0").strip()
                            try:
                                t_alt = int(round(float(t_alt_txt)))
                            except ValueError:
                                t_alt = 0
                            t_oct_txt = (st_t_el.findtext("tuning-octave") or "").strip()
                            if t_step and t_oct_txt:
                                try:
                                    t_oct = int(t_oct_txt)
                                    tunings_parsed.append((t_line, t_step, t_alt, t_oct))
                                except ValueError:
                                    pass
                        if tunings_parsed:
                            tunings_parsed.sort(key=lambda t: t[0])
                            for s in target_staves:
                                if s in active_staff_tunings and not active_staff_tunings[s]:
                                    active_staff_tunings[s] = list(tunings_parsed)

                    # Clef(s)
                    for clef_el in child.findall("clef"):
                        c_num = clef_el.attrib.get("number")
                        s = int(c_num) if (c_num and c_num.isdigit()) else 1
                        if s not in active_clef:
                            continue
                        explicit_clef_seen[s] = True
                        new_clef = _mxml_clef_code(clef_el, staff_lines=active_staff_lines.get(s, 5))
                        if seen_any_note_or_rest and beat_cursor > 1e-4:
                            if new_clef != active_clef[s]:
                                mid_changes[s].append(MidMeasureChange(beat_cursor, "clef", new_clef))
                                active_clef[s] = new_clef
                        else:
                            if new_clef != active_clef[s] or m_idx == 0:
                                clef_change[s] = m_idx > 0 and new_clef != active_clef[s]
                                active_clef[s] = new_clef
                                meas_start_clef[s] = new_clef

                    # Transposition (<transpose>)
                    for tr_el in child.findall("transpose"):
                        try:
                            tr_dia = int((tr_el.findtext("diatonic") or "0").strip())
                            tr_chr = int((tr_el.findtext("chromatic") or "0").strip())
                            tr_oct = int((tr_el.findtext("octave-change") or "0").strip())
                            tr_num = tr_el.attrib.get("number")
                            target_staves = (
                                [int(tr_num)] if (tr_num and tr_num.isdigit()) else list(range(1, n_staves + 1))
                            )
                            for s in target_staves:
                                if s in measure_transpose:
                                    measure_transpose[s] = (tr_dia, tr_chr, tr_oct)
                        except ValueError:
                            pass

                    # Measure style: multi-bar rest, stateful measure-repeat, stateful slash
                    for ms_el in child.findall("measure-style"):
                        ms_num = ms_el.attrib.get("number")
                        ms_staves = (
                            [int(ms_num)] if (ms_num and ms_num.isdigit()) else list(range(1, n_staves + 1))
                        )
                        mr_el = ms_el.find("multiple-rest")
                        if mr_el is not None and mr_el.text:
                            try:
                                mr_n = int(mr_el.text.strip())
                                if mr_n > 1:
                                    for s in ms_staves:
                                        if s in multi_bar_rest:
                                            multi_bar_rest[s] = mr_n
                            except ValueError:
                                pass

                        mrep_el = ms_el.find("measure-repeat")
                        if mrep_el is not None:
                            mrep_type = (mrep_el.attrib.get("type") or "").strip().lower()
                            if mrep_type == "start":
                                try:
                                    mrep_n = int((mrep_el.text or "1").strip() or "1")
                                except ValueError:
                                    mrep_n = 1
                                mrep_clamped = max(1, min(4, mrep_n))
                                for s in ms_staves:
                                    if s in active_measure_repeat:
                                        active_measure_repeat[s] = mrep_clamped
                                        measure_repeat[s] = mrep_clamped
                            elif mrep_type == "stop":
                                for s in ms_staves:
                                    if s in active_measure_repeat:
                                        active_measure_repeat[s] = 0
                                        measure_repeat[s] = 0

                        slash_el = ms_el.find("slash")
                        if slash_el is not None:
                            sl_type = (slash_el.attrib.get("type") or "").strip().lower()
                            sl_stems = (slash_el.attrib.get("use-stems") or "").strip().lower() == "yes"
                            if sl_type == "start":
                                for s in ms_staves:
                                    if s in active_slash:
                                        active_slash[s] = True
                                        active_slash_use_stems[s] = sl_stems
                            elif sl_type == "stop":
                                for s in ms_staves:
                                    if s in active_slash:
                                        active_slash[s] = False
                                        active_slash_use_stems[s] = False

                elif tag == "backup":
                    beam_open_by_voice.clear()
                    dur_txt = child.findtext("duration")
                    if dur_txt:
                        try:
                            beat_cursor = max(0.0, beat_cursor - float(dur_txt) / float(divisions))
                        except ValueError:
                            pass

                elif tag == "forward":
                    dur_txt = child.findtext("duration")
                    if dur_txt:
                        try:
                            beat_cursor += float(dur_txt) / float(divisions)
                        except ValueError:
                            pass

                elif tag == "direction":
                    raw_pl = (child.attrib.get("placement") or "").strip().lower()
                    placement = raw_pl if raw_pl in ("above", "below") else "below"
                    words_placement = raw_pl if raw_pl in ("above", "below") else "above"
                    d_staff_txt = child.findtext("staff")
                    d_staff = int(d_staff_txt) if (d_staff_txt and d_staff_txt.isdigit()) else 1
                    d_staff = max(1, min(n_staves, d_staff))
                    dir_beat = _beat_with_offset(child, beat_cursor, divisions)
                    snd_el = child.find("sound")
                    has_sound_tempo = snd_el is not None and bool((snd_el.attrib.get("tempo") or "").strip())
                    has_dir_met = any(dt2.find("metronome") is not None for dt2 in child.findall("direction-type"))

                    for dt in child.findall("direction-type"):
                        # Dynamics
                        dyn_el = dt.find("dynamics")
                        if dyn_el is not None:
                            for d_child in dyn_el:
                                d_txt = d_child.tag if d_child.tag != "other-dynamics" else (d_child.text or "")
                                if d_txt:
                                    dynamics[d_staff].append(
                                        DynamicEvent(beat_offset=dir_beat, text=d_txt.strip(), placement=placement)
                                    )
                        # Hairpin wedge
                        wedge_el = dt.find("wedge")
                        if wedge_el is not None:
                            wtype = (wedge_el.attrib.get("type") or "").lower()
                            wnum = int(wedge_el.attrib.get("number", "1") or "1")
                            if wtype in ("crescendo", "diminuendo"):
                                open_hairpins[(d_staff, wnum)] = (wtype, m_idx, dir_beat, placement)
                            elif wtype == "stop":
                                h_key = (d_staff, wnum)
                                if h_key not in open_hairpins:
                                    # Fallback match any staff of the same part with same wedge number
                                    # (e.g. grand-staff piano where <wedge type="stop"> omits <staff>
                                    # and defaults to staff 1 after a staff-2 crescendo/diminuendo).
                                    match = next((k for k in open_hairpins if k[1] == wnum), None)
                                    h_key = match if match is not None else h_key
                                if h_key in open_hairpins:
                                    wkind, sm, sb, wpl = open_hairpins.pop(h_key)
                                    staff_hairpins[h_key[0]].append(
                                        HairpinSpan(
                                            kind=wkind,
                                            start_measure=sm,
                                            start_beat=sb,
                                            end_measure=m_idx,
                                            end_beat=dir_beat,
                                            placement=wpl,
                                        )
                                    )
                        # Octave shift (8va / 8vb / 15ma / 15mb)
                        oct_el = dt.find("octave-shift")
                        if oct_el is not None:
                            otype = (oct_el.attrib.get("type") or "").strip().lower()
                            onum = int(oct_el.attrib.get("number", "1") or "1")
                            try:
                                osize = int(oct_el.attrib.get("size", "8") or "8")
                            except ValueError:
                                osize = 8
                            if otype in ("up", "down"):
                                default_pl = "above" if otype == "down" else "below"
                                raw_opl = (child.attrib.get("placement") or "").strip().lower()
                                opl = raw_opl if raw_opl in ("above", "below") else default_pl
                                open_ottavas[(d_staff, onum)] = (otype, osize, m_idx, dir_beat, opl)
                            elif otype == "stop":
                                o_key = (d_staff, onum)
                                if o_key not in open_ottavas:
                                    # Fallback match any staff of the same part with same octave-shift number
                                    # (e.g. grand-staff piano where <octave-shift type="stop"> omits <staff>
                                    # and defaults to staff 1 after a staff-2 8va/8vb/15ma/15mb).
                                    match = next((k for k in open_ottavas if k[1] == onum), None)
                                    o_key = match if match is not None else o_key
                                if o_key in open_ottavas:
                                    okind, osize_open, sm, sb, opl = open_ottavas.pop(o_key)
                                    staff_ottavas[o_key[0]].append(
                                        OttavaSpan(
                                            kind=okind,
                                            size=osize_open,
                                            start_measure=sm,
                                            start_beat=sb,
                                            end_measure=m_idx,
                                            end_beat=dir_beat,
                                            placement=opl,
                                        )
                                    )
                        # Pedal (<pedal>)
                        ped_el = dt.find("pedal")
                        if ped_el is not None:
                            ptype = (ped_el.attrib.get("type") or "start").strip().lower()
                            p_line = (ped_el.attrib.get("line") or "yes").strip().lower() != "no"
                            p_sign = (ped_el.attrib.get("sign") or "yes").strip().lower() != "no"
                            p_pl = placement
                            p_text = (ped_el.text or "").strip() or None
                            p_kind_attr = (ped_el.attrib.get("kind") or "").strip().lower()
                            p_sost_attr = (ped_el.attrib.get("sostenuto") or "").strip().lower() == "yes"
                            p_soft_attr = (ped_el.attrib.get("soft") or "").strip().lower() == "yes"
                            if ptype in ("sostenuto", "sost") or p_sost_attr or "sost" in p_kind_attr:
                                p_kind = "sostenuto"
                            elif ptype in ("una-corda", "soft") or p_soft_attr or "una" in p_kind_attr or "soft" in p_kind_attr or "uc" in p_kind_attr:
                                p_kind = "una-corda"
                            else:
                                p_kind = "sustain"
                            if ptype in ("start", "sostenuto", "una-corda", "soft", "resume"):
                                if d_staff in open_pedals:
                                    okind, sm, sb, oline, osign, opl, otext = open_pedals.pop(d_staff)
                                    staff_pedals[d_staff].append(
                                        PedalSpan(
                                            kind=okind,
                                            start_measure=sm,
                                            start_beat=sb,
                                            end_measure=m_idx,
                                            end_beat=dir_beat,
                                            line=oline,
                                            sign=osign,
                                            placement=opl,
                                            text=otext,
                                        )
                                    )
                                open_pedals[d_staff] = (p_kind, m_idx, dir_beat, p_line, p_sign, p_pl, p_text)
                            elif ptype == "change":
                                p_key = d_staff if d_staff in open_pedals else next(iter(open_pedals), None)
                                if p_key is not None and p_key in open_pedals:
                                    okind, sm, sb, oline, osign, opl, otext = open_pedals.pop(p_key)
                                    staff_pedals[p_key].append(
                                        PedalSpan(
                                            kind=okind,
                                            start_measure=sm,
                                            start_beat=sb,
                                            end_measure=m_idx,
                                            end_beat=dir_beat,
                                            line=oline,
                                            sign=osign,
                                            placement=opl,
                                            text=otext,
                                        )
                                    )
                                    open_pedals[p_key] = (okind, m_idx, dir_beat, oline, osign, p_pl or opl, p_text or otext)
                                else:
                                    open_pedals[d_staff] = (p_kind, m_idx, dir_beat, p_line, p_sign, p_pl, p_text)
                            elif ptype in ("stop", "discontinue"):
                                p_key = d_staff if d_staff in open_pedals else next(iter(open_pedals), None)
                                if p_key is not None and p_key in open_pedals:
                                    okind, sm, sb, oline, osign, opl, otext = open_pedals.pop(p_key)
                                    staff_pedals[p_key].append(
                                        PedalSpan(
                                            kind=okind,
                                            start_measure=sm,
                                            start_beat=sb,
                                            end_measure=m_idx,
                                            end_beat=dir_beat,
                                            line=oline,
                                            sign=osign,
                                            placement=opl,
                                            text=otext,
                                        )
                                    )
                        # Segno / Coda navigation symbols (<segno/>, <coda/>)
                        if dt.find("segno") is not None:
                            navigations[d_staff].append(
                                NavigationEvent(beat_offset=dir_beat, kind="segno", placement=words_placement)
                            )
                        if dt.find("coda") is not None:
                            navigations[d_staff].append(
                                NavigationEvent(beat_offset=dir_beat, kind="coda", placement=words_placement)
                            )
                        # Rehearsal mark (<rehearsal>)
                        for reh_el in dt.findall("rehearsal"):
                            reh_txt = (reh_el.text or "").strip()
                            if reh_txt:
                                enc = (reh_el.attrib.get("enclosure") or "rectangle").strip().lower()
                                rehearsals[d_staff].append(
                                    RehearsalEvent(
                                        beat_offset=dir_beat,
                                        text=reh_txt,
                                        enclosure=enc or "rectangle",
                                        placement=words_placement,
                                    )
                                )
                        # Tempo / Words (join all non-empty <words> children to avoid truncation)
                        words_els = dt.findall("words")
                        words_parts = [
                            w_el.text.strip()
                            for w_el in words_els
                            if w_el.text and w_el.text.strip()
                        ]
                        if words_parts:
                            joined_words = " ".join(words_parts)
                            w_fs = next(
                                (
                                    (w_el.attrib.get("font-style") or "").strip().lower()
                                    for w_el in words_els
                                    if (w_el.attrib.get("font-style") or "").strip()
                                ),
                                None,
                            )
                            w_fw = next(
                                (
                                    (w_el.attrib.get("font-weight") or "").strip().lower()
                                    for w_el in words_els
                                    if (w_el.attrib.get("font-weight") or "").strip()
                                ),
                                None,
                            )
                            w_kind = (
                                "tempo"
                                if (has_sound_tempo or has_dir_met or _is_tempo_words(joined_words))
                                else "words"
                            )
                            tempos[d_staff].append(
                                TempoEvent(
                                    beat_offset=dir_beat,
                                    text=joined_words,
                                    placement=words_placement,
                                    kind=w_kind,
                                    font_style=w_fs,
                                    font_weight=w_fw,
                                )
                            )
                        met_el = dt.find("metronome")
                        if met_el is not None:
                            met_units: List[List[Any]] = []
                            pm = ""
                            for m_ch in met_el:
                                if m_ch.tag == "beat-unit":
                                    bu_name = (m_ch.text or "quarter").strip().lower()
                                    met_units.append([_METRONOME_UNIT_TO_SYM.get(bu_name, "q"), 0])
                                elif m_ch.tag == "beat-unit-dot":
                                    if met_units:
                                        met_units[-1][1] += 1
                                elif m_ch.tag == "per-minute":
                                    pm = (m_ch.text or "").strip()
                            met_txt = ""
                            if met_units and pm:
                                met_txt = f"{met_units[0][0]}{'.' * met_units[0][1]} = {pm}"
                            elif len(met_units) >= 2:
                                lhs_s = f"{met_units[0][0]}{'.' * met_units[0][1]}"
                                rhs_s = f"{met_units[1][0]}{'.' * met_units[1][1]}"
                                met_txt = f"{lhs_s} = {rhs_s}"
                            if met_txt:
                                if (met_el.attrib.get("parentheses") or "").strip().lower() == "yes":
                                    met_txt = f"({met_txt})"
                                met_fs = (met_el.attrib.get("font-style") or "").strip().lower() or None
                                met_fw = (met_el.attrib.get("font-weight") or "").strip().lower() or None
                                tempos[d_staff].append(
                                    TempoEvent(
                                        beat_offset=dir_beat,
                                        text=met_txt,
                                        placement=words_placement,
                                        kind="tempo",
                                        font_style=met_fs,
                                        font_weight=met_fw,
                                    )
                                )
                        od_el = dt.find("other-direction")
                        if od_el is not None:
                            od_txt = (od_el.text or "").strip()
                            if od_txt:
                                od_fs = (od_el.attrib.get("font-style") or "").strip().lower() or None
                                od_fw = (od_el.attrib.get("font-weight") or "").strip().lower() or None
                                tempos[d_staff].append(
                                    TempoEvent(
                                        beat_offset=dir_beat,
                                        text=od_txt,
                                        placement=words_placement,
                                        kind="other",
                                        font_style=od_fs,
                                        font_weight=od_fw,
                                    )
                                )
                    if snd_el is not None:
                        ic_el = snd_el.find("instrument-change")
                        if ic_el is not None:
                            ic_lbl = (
                                (ic_el.findtext("instrument-sound") or "").strip().split(".")[-1]
                                or (ic_el.attrib.get("id") or "").strip()
                                or "Inst."
                            )
                            if ic_lbl:
                                measure_inst_change[d_staff] = f"to {ic_lbl.replace('-', ' ').title()}"

                elif tag == "sound":
                    ic_el = child.find("instrument-change")
                    if ic_el is not None:
                        ic_lbl = (
                            (ic_el.findtext("instrument-sound") or "").strip().split(".")[-1]
                            or (ic_el.attrib.get("id") or "").strip()
                            or "Inst."
                        )
                        if ic_lbl:
                            measure_inst_change[1] = f"to {ic_lbl.replace('-', ' ').title()}"

                elif tag == "harmony":
                    h_beat = _beat_with_offset(child, beat_cursor, divisions)
                    h_staff_txt = child.findtext("staff")
                    h_staff = int(h_staff_txt) if (h_staff_txt and h_staff_txt.isdigit()) else 1
                    h_staff = max(1, min(n_staves, h_staff))
                    h_pl = (child.attrib.get("placement") or "above").strip().lower()
                    if h_pl not in ("above", "below"):
                        h_pl = "above"
                    h_parens = (child.attrib.get("parentheses") or "").strip().lower() == "yes"
                    r_el = child.find("root")
                    r_step = (r_el.findtext("root-step") or "").strip().upper() if r_el is not None else ""
                    r_alt_txt = (r_el.findtext("root-alter") or "0").strip() if r_el is not None else "0"
                    try:
                        r_alt = int(float(r_alt_txt))
                    except ValueError:
                        r_alt = 0
                    k_el = child.find("kind")
                    k_name = (k_el.text or "").strip().lower() if k_el is not None else ""
                    k_text_attr = (k_el.attrib.get("text") or "").strip() if k_el is not None else ""
                    k_use_sym = (
                        (k_el.attrib.get("use-symbols") or "").strip().lower() == "yes"
                        if k_el is not None
                        else False
                    )
                    _KIND_MAP = {
                        "major": "",
                        "minor": "m",
                        "augmented": "aug",
                        "diminished": "dim",
                        "dominant": "7",
                        "dominant-seventh": "7",
                        "major-seventh": "maj7",
                        "minor-seventh": "m7",
                        "diminished-seventh": "dim7",
                        "augmented-seventh": "aug7",
                        "half-diminished": "m7b5",
                        "major-minor": "mMaj7",
                        "minor-major": "mMaj7",
                        "major-sixth": "6",
                        "minor-sixth": "m6",
                        "dominant-ninth": "9",
                        "major-ninth": "maj9",
                        "minor-ninth": "m9",
                        "augmented-ninth": "aug9",
                        "dominant-11th": "11",
                        "major-11th": "maj11",
                        "minor-11th": "m11",
                        "dominant-13th": "13",
                        "major-13th": "maj13",
                        "minor-13th": "m13",
                        "suspended-second": "sus2",
                        "suspended-fourth": "sus4",
                        "pedal": "ped",
                        "power": "5",
                        "other": "",
                        "none": "N.C.",
                    }
                    _KIND_SYMBOL_MAP = {
                        "minor": "-",
                        "minor-sixth": "-6",
                        "minor-seventh": "-7",
                        "minor-ninth": "-9",
                        "minor-11th": "-11",
                        "minor-13th": "-13",
                        "major-seventh": "Δ7",
                        "major-ninth": "Δ9",
                        "major-11th": "Δ11",
                        "major-13th": "Δ13",
                        "major-minor": "-Δ7",
                        "minor-major": "-Δ7",
                        "half-diminished": "ø7",
                        "diminished": "°",
                        "diminished-seventh": "°7",
                        "augmented": "+",
                        "augmented-seventh": "+7",
                        "augmented-ninth": "+9",
                    }
                    parsed_degrees: List[Tuple[str, int, str]] = []
                    if k_name == "none" or k_text_attr.upper() in ("N.C.", "NC", "NO CHORD"):
                        chord_str = k_text_attr or "N.C."
                        b_step, b_alt = "", 0
                    else:
                        alt_sym = "#" * r_alt if r_alt > 0 else ("b" * abs(r_alt) if r_alt < 0 else "")
                        if k_use_sym and k_name in _KIND_SYMBOL_MAP and k_text_attr in ("", "6", "7", "9", "11", "13"):
                            kind_sym = _KIND_SYMBOL_MAP[k_name]
                        elif k_text_attr:
                            kind_sym = k_text_attr
                        else:
                            kind_sym = _KIND_MAP.get(k_name, "")
                        ks_norm = (
                            kind_sym.replace("\u266d", "b")
                            .replace("\u266f", "#")
                            .replace("\u266e", "")
                            .replace("\u2212", "-")
                            .replace("\u2013", "-")
                        )
                        deg_parts: List[str] = []
                        for deg_el in child.findall("degree"):
                            d_val = (deg_el.findtext("degree-value") or "").strip()
                            d_alt_s = (deg_el.findtext("degree-alter") or "0").strip()
                            d_type = (deg_el.findtext("degree-type") or "add").strip().lower()
                            try:
                                d_alt = int(float(d_alt_s))
                            except ValueError:
                                d_alt = 0
                            if d_val:
                                parsed_degrees.append((d_val, d_alt, d_type))
                                da = "#" * d_alt if d_alt > 0 else ("b" * abs(d_alt) if d_alt < 0 else "")
                                d_esc = re.escape(d_val)
                                if d_type == "subtract":
                                    deg_tok = f"(no{d_val})"
                                    if re.search(rf"(?:no|omit)\s*{d_esc}(?!\d)", ks_norm, re.IGNORECASE):
                                        continue
                                elif d_type == "add" and d_alt == 0:
                                    deg_tok = f"add{d_val}"
                                    if (
                                        re.search(rf"(?:add|[(/, ])\s*{d_esc}(?!\d)", ks_norm, re.IGNORECASE)
                                        or re.search(rf"(?:^|[^\d#b+-]){d_esc}(?!\d)", ks_norm)
                                        or (d_val == "9" and re.search(r"6\s*/?\s*9|6\(9\)", ks_norm))
                                    ):
                                        continue
                                else:
                                    deg_tok = f"{da}{d_val}"
                                    already_in_kind = deg_tok in ks_norm or (
                                        bool(k_text_attr) and "alt" in ks_norm.lower()
                                    )
                                    if not already_in_kind and d_alt < 0:
                                        if re.search(rf"(?:b|-)\s*{d_esc}(?!\d)", ks_norm):
                                            already_in_kind = True
                                        elif d_val == "5" and any(sym in kind_sym for sym in ("ø", "Ø", "∅", "⌀")):
                                            already_in_kind = True
                                    elif not already_in_kind and d_alt > 0:
                                        if re.search(rf"(?:#|\+)\s*{d_esc}(?!\d)", ks_norm):
                                            already_in_kind = True
                                        elif d_val == "5" and (
                                            re.search(r"\+(?!\d)", ks_norm)
                                            or "aug" in ks_norm.lower()
                                        ):
                                            already_in_kind = True
                                    if already_in_kind:
                                        continue
                                deg_parts.append(deg_tok)
                        b_el = child.find("bass")
                        b_step = (b_el.findtext("bass-step") or "").strip().upper() if b_el is not None else ""
                        b_alt_txt = (b_el.findtext("bass-alter") or "0").strip() if b_el is not None else "0"
                        try:
                            b_alt = int(float(b_alt_txt))
                        except ValueError:
                            b_alt = 0
                        bass_sym = ""
                        if b_step:
                            ba = "#" * b_alt if b_alt > 0 else ("b" * abs(b_alt) if b_alt < 0 else "")
                            bass_sym = f"/{b_step}{ba}"
                        root_str = f"{r_step}{alt_sym}"
                        has_root_prefix = False
                        if "|" in kind_sym:
                            has_root_prefix = True
                        elif root_str and ks_norm.startswith(root_str):
                            rest_ks = ks_norm[len(root_str):]
                            if not rest_ks:
                                has_root_prefix = True
                            elif alt_sym:
                                has_root_prefix = rest_ks[0] not in ("#", "b")
                            elif rest_ks[0] not in ("#", "b") and not (r_step == "A" and ks_norm.startswith("Alt")):
                                has_root_prefix = True
                        base_chord = kind_sym if has_root_prefix else f"{root_str}{kind_sym}"
                        if bass_sym and has_root_prefix and ks_norm.endswith(bass_sym):
                            bass_sym_out = ""
                        else:
                            bass_sym_out = bass_sym
                        chord_str = f"{base_chord}{''.join(deg_parts)}{bass_sym_out}".strip()
                    parsed_frame: Optional[ChordFrame] = None
                    fr_el = child.find("frame")
                    if fr_el is not None:
                        try:
                            fr_strings = int((fr_el.findtext("frame-strings") or "6").strip())
                        except ValueError:
                            fr_strings = 6
                        try:
                            fr_frets = int((fr_el.findtext("frame-frets") or "4").strip())
                        except ValueError:
                            fr_frets = 4
                        try:
                            fr_first = int((fr_el.findtext("first-fret") or "1").strip())
                        except ValueError:
                            fr_first = 1
                        fr_notes: List[Tuple[int, int, Optional[str]]] = []
                        for fn_el in fr_el.findall("frame-note"):
                            try:
                                fn_str = int((fn_el.findtext("string") or "0").strip())
                                fn_fret = int((fn_el.findtext("fret") or "0").strip())
                            except ValueError:
                                continue
                            barre_el = fn_el.find("barre")
                            barre_type = (
                                (barre_el.attrib.get("type") or "").strip().lower() or None
                                if barre_el is not None
                                else None
                            )
                            fr_notes.append((fn_str, fn_fret, barre_type))
                        parsed_frame = ChordFrame(
                            strings=max(1, fr_strings),
                            frets=max(1, fr_frets),
                            first_fret=max(1, fr_first),
                            notes=fr_notes,
                        )
                    if chord_str or parsed_frame is not None:
                        harmonies[h_staff].append(
                            HarmonyEvent(
                                beat_offset=h_beat,
                                text=chord_str,
                                root_step=r_step,
                                root_alter=r_alt,
                                kind=k_name,
                                kind_text=k_text_attr,
                                bass_step=b_step,
                                bass_alter=b_alt,
                                placement=h_pl,
                                degrees=parsed_degrees,
                                frame=parsed_frame,
                                kind_use_symbols=k_use_sym,
                                parentheses=h_parens,
                            )
                        )

                elif tag == "figured-bass":
                    fb_beat = _beat_with_offset(child, beat_cursor, divisions)
                    fb_staff_txt = child.findtext("staff")
                    fb_staff = int(fb_staff_txt) if (fb_staff_txt and fb_staff_txt.isdigit()) else 1
                    fb_staff = max(1, min(n_staves, fb_staff))
                    fb_pl = (child.attrib.get("placement") or "below").strip().lower()
                    if fb_pl not in ("above", "below"):
                        fb_pl = "below"
                    fb_parens = (child.attrib.get("parentheses") or "").strip().lower() == "yes"
                    _FB_ACC_MAP = {
                        "sharp": "#",
                        "flat": "b",
                        "natural": "n",
                        "double-sharp": "x",
                        "flat-flat": "bb",
                        "slash": "/",
                        "back-slash": "\\",
                        "vertical": "+",
                    }
                    fig_rows: List[str] = []
                    has_extend = False
                    for fig_el in child.findall("figure"):
                        pref = _FB_ACC_MAP.get((fig_el.findtext("prefix") or "").strip().lower(), "")
                        fnum = (fig_el.findtext("figure-number") or "").strip()
                        suff = _FB_ACC_MAP.get((fig_el.findtext("suffix") or "").strip().lower(), "")
                        if fig_el.find("extend") is not None:
                            has_extend = True
                        row_txt = f"{pref}{fnum}{suff}".strip()
                        if row_txt:
                            fig_rows.append(row_txt)
                    if fig_rows or has_extend:
                        figured_bass[fb_staff].append(
                            FiguredBassEvent(
                                beat_offset=fb_beat,
                                figures=fig_rows,
                                extend=has_extend,
                                placement=fb_pl,
                                parentheses=fb_parens,
                            )
                        )

                elif tag == "barline":
                    loc = (child.attrib.get("location") or "right").lower()
                    bstyle = (child.findtext("bar-style") or "").lower()
                    rep_el = child.find("repeat")
                    end_els = child.findall("ending")
                    if not end_els:
                        end_els = []

                    if loc == "left":
                        if rep_el is not None and rep_el.attrib.get("direction") == "forward":
                            left_barline = "repeat_left"
                    else:
                        if rep_el is not None and rep_el.attrib.get("direction") == "backward":
                            right_barline = "repeat_right"
                        elif bstyle in ("light-heavy", "final"):
                            right_barline = "final"
                        elif bstyle in ("light-light", "double"):
                            right_barline = "double"

                    for end_el in end_els:
                        etype = (end_el.attrib.get("type") or "").lower()
                        enum_attr = (end_el.attrib.get("number") or "1").strip() or "1"
                        raw_etxt = (end_el.text or "").strip()
                        etxt = raw_etxt if raw_etxt else f"{enum_attr}."
                        if etype == "start":
                            for s in range(1, n_staves + 1):
                                if s in open_volta and m_idx > open_volta[s].start_measure:
                                    open_volta[s].end_measure = m_idx - 1
                                    open_volta[s].closed_right = False
                            vb = VoltaBracket(
                                text=etxt,
                                start_measure=m_idx,
                                end_measure=m_idx,
                                closed_right=False,
                                number=enum_attr,
                            )
                            for s in range(1, n_staves + 1):
                                open_volta[s] = vb
                                volta_for_measure[s] = vb
                        elif etype in ("stop", "discontinue"):
                            for s in range(1, n_staves + 1):
                                if s in open_volta:
                                    open_volta[s].end_measure = m_idx
                                    open_volta[s].closed_right = (etype == "stop")
                                    volta_for_measure[s] = open_volta[s]
                                    del open_volta[s]

                elif tag == "note":
                    seen_any_note_or_rest = True
                    is_chord = child.find("chord") is not None
                    is_cue = child.find("cue") is not None
                    grace_el = child.find("grace")
                    is_grace = grace_el is not None
                    grace_slash = bool(grace_el is not None and grace_el.attrib.get("slash") == "yes")

                    st_txt = child.findtext("staff")
                    s = int(st_txt) if (st_txt and st_txt.isdigit()) else 1
                    s = max(1, min(n_staves, s))

                    v_txt = child.findtext("voice")
                    try:
                        raw_voice = int(v_txt) if v_txt else 1
                    except ValueError:
                        raw_voice = 1
                    vkey = (s, raw_voice)
                    if vkey not in staff_voice_map:
                        used_on_staff = {v for (st_k, _), v in staff_voice_map.items() if st_k == s}
                        preferred = raw_voice if (1 <= raw_voice <= 4) else (((raw_voice - 1) % 4) + 1)
                        if preferred not in used_on_staff:
                            staff_voice_map[vkey] = preferred
                        else:
                            avail = [v for v in (1, 2, 3, 4) if v not in used_on_staff]
                            staff_voice_map[vkey] = avail[0] if avail else preferred
                    voice = staff_voice_map[vkey]

                    dur_txt = child.findtext("duration")
                    dur_beats = (float(dur_txt) / float(divisions)) if (dur_txt and not is_grace) else 0.0
                    raw_type = child.findtext("type")
                    dots = len(child.findall("dot"))

                    # Tuplet / time-modification
                    tm_el = child.find("time-modification")
                    t_actual: Optional[int] = None
                    t_normal: Optional[int] = None
                    if tm_el is not None:
                        try:
                            t_actual = int(tm_el.findtext("actual-notes") or "0") or None
                            t_normal = int(tm_el.findtext("normal-notes") or "0") or None
                        except ValueError:
                            pass

                    notations = child.find("notations")
                    t_pos: Optional[str] = None
                    t_id: Optional[int] = None
                    if not (is_grace or is_chord):
                        if notations is not None:
                            tup_el = notations.find("tuplet")
                            if tup_el is not None:
                                ttype = (tup_el.attrib.get("type") or "").lower()
                                if ttype == "start":
                                    t_id = tuplet_counter
                                    tuplet_counter += 1
                                    tuplet_active[(s, voice)] = (t_id, t_actual or 3, t_normal or 2, False)
                                    t_pos = "start"
                                elif ttype == "stop":
                                    cur = tuplet_active.pop((s, voice), None)
                                    if cur is not None:
                                        t_id, t_actual, t_normal, _ = cur
                                    t_pos = "stop"
                        if t_id is None and (s, voice) in tuplet_active and tuplet_active[(s, voice)] is not None:
                            cur_tid, ta, tn, is_imp = tuplet_active[(s, voice)]  # type: ignore[misc]
                            if is_imp and (not t_actual or not t_normal or t_actual == t_normal or (t_actual, t_normal) != (ta, tn)):
                                # Auto-close implicit <time-modification> tuplet when time-modification ends or changes
                                tuplet_active.pop((s, voice), None)
                                for prev_ev in reversed(events_by_staff[s]):
                                    if getattr(prev_ev, "tuplet_id", None) == cur_tid:
                                        if getattr(prev_ev, "tuplet_pos", None) != "start":
                                            prev_ev.tuplet_pos = "stop"
                                        break
                                if t_actual and t_normal and t_actual != t_normal:
                                    t_id = tuplet_counter
                                    tuplet_counter += 1
                                    tuplet_active[(s, voice)] = (t_id, t_actual, t_normal, True)
                                    t_pos = "start"
                            else:
                                t_id = cur_tid
                                t_actual = t_actual or ta
                                t_normal = t_normal or tn
                                t_pos = "middle"
                        elif t_id is None and t_actual and t_normal and t_actual != t_normal:
                            # Implicit tuplet via time-modification only
                            t_id = tuplet_counter
                            tuplet_counter += 1
                            tuplet_active[(s, voice)] = (t_id, t_actual, t_normal, True)
                            t_pos = "start"

                    # Rest
                    rest_el = child.find("rest")
                    if rest_el is not None:
                        is_hidden_r = (
                            (child.attrib.get("print-object") or "").strip().lower() == "no"
                            or (rest_el.attrib.get("print-object") or "").strip().lower() == "no"
                        )
                        is_mr = rest_el.attrib.get("measure") == "yes"
                        dur_kind = "whole" if is_mr else _normalize_duration_kind(raw_type)
                        if raw_type is None and not is_mr and dur_beats > 0:
                            # Infer duration kind from beats
                            if dur_beats >= 3.5:
                                dur_kind = "whole"
                            elif dur_beats >= 1.75:
                                dur_kind = "half"
                            elif dur_beats >= 0.85:
                                dur_kind = "quarter"
                            elif dur_beats >= 0.4:
                                dur_kind = "eighth"
                            else:
                                dur_kind = "16th"
                        arts: List[str] = []
                        if notations is not None and notations.find("fermata") is not None:
                            arts.append("fermata")
                        ev_r = RestEvent(
                            duration_kind=dur_kind,
                            dots=dots,
                            beat_offset=beat_cursor,
                            is_measure_rest=is_mr,
                            voice=voice,
                            multi_measure_count=multi_bar_rest[s] if is_mr else 0,
                            articulations=arts,
                            tuplet_id=t_id,
                            tuplet_actual=t_actual,
                            tuplet_normal=t_normal,
                            tuplet_pos=t_pos,
                            is_cue=is_cue,
                            hidden=is_hidden_r,
                        )
                        events_by_staff[s].append(ev_r)
                        last_grace_note.pop((s, voice), None)
                        beam_open[(s, voice)] = None
                        beam_open_by_voice[voice] = None
                        beat_cursor += dur_beats
                        continue

                    # Pitch or Unpitched (percussion)
                    pitch_el = child.find("pitch")
                    unpitched_el = child.find("unpitched") if pitch_el is None else None
                    if pitch_el is None and unpitched_el is None:
                        if not is_chord and not is_grace:
                            beat_cursor += dur_beats
                        continue

                    # Explicit notehead shape (e.g. 'x' / 'circle-x' for hi-hat/cymbals)
                    nh_el = child.find("notehead")
                    nh_str: Optional[str] = None
                    if nh_el is not None and nh_el.text:
                        nh_raw = nh_el.text.strip().lower()
                        if nh_raw in ("x", "cross", "nh-x"):
                            nh_str = "x"
                        elif nh_raw in ("circle-x", "circled-x", "nh-circle-x"):
                            nh_str = "circle-x"
                        elif nh_raw in ("diamond", "slash", "triangle", "square", "normal"):
                            nh_str = nh_raw
                    if active_slash.get(s, False) and (nh_str is None or nh_str == "normal"):
                        nh_str = "slash"

                    if pitch_el is not None:
                        letter = (pitch_el.findtext("step") or "C").strip().upper()
                        octave = int(pitch_el.findtext("octave") or "4")
                        alter_txt = pitch_el.findtext("alter")
                        if alter_txt:
                            _alt_f = float(alter_txt)
                            alter: Union[int, float] = (
                                int(round(_alt_f)) if abs(_alt_f - round(_alt_f)) < 1e-6 else _alt_f
                            )
                        else:
                            alter = 0
                        is_unpitched = False
                    else:
                        letter = (unpitched_el.findtext("display-step") or "B").strip().upper()
                        octave = int(unpitched_el.findtext("display-octave") or "4")
                        alter = 0
                        is_unpitched = True
                        is_slash_note = (nh_str == "slash") or active_slash.get(s, False)
                        if not explicit_clef_seen.get(s, False) and not is_slash_note:
                            staff_has_unpitched[s] = True
                            if active_clef[s] == "G-2":
                                active_clef[s] = "percussion-2"
                    st_step = _diatonic_to_staff_step(letter, octave, active_clef[s])

                    # Accidental & courtesy
                    acc_el = child.find("accidental")
                    acc_str: Optional[str] = None
                    is_courtesy = False
                    if acc_el is not None:
                        acc_str = _normalize_accidental(acc_el.text)
                        is_courtesy = (
                            acc_el.attrib.get("parentheses") == "yes"
                            or acc_el.attrib.get("cautionary") == "yes"
                        )

                    # Ties
                    t_start = False
                    t_stop = False
                    for tel in child.findall("tie"):
                        if tel.attrib.get("type") == "start":
                            t_start = True
                        elif tel.attrib.get("type") == "stop":
                            t_stop = True
                    if notations is not None:
                        for tel in notations.findall("tied"):
                            if tel.attrib.get("type") == "start":
                                t_start = True
                            elif tel.attrib.get("type") == "stop":
                                t_stop = True

                    # Slurs, Articulations, Technical (TAB/sticking/bowing/fingering), Ornaments, Fermata
                    s_starts: List[int] = []
                    s_stops: List[int] = []
                    arts_n: List[str] = []
                    fingerings_n: List[str] = []
                    note_string: Optional[int] = None
                    note_fret: Optional[int] = None
                    hopo_starts_n: List[Tuple[int, str]] = []
                    hopo_stops_n: List[int] = []
                    note_bend: Optional[Tuple[float, bool, bool]] = None
                    note_sticking: Optional[str] = None
                    trem_2n_start: Optional[int] = None
                    trem_2n_stop: bool = False
                    gliss_starts_n: List[Tuple[int, str, str]] = []
                    gliss_stops_n: List[int] = []
                    if notations is not None:
                        for sl_el in notations.findall("slur"):
                            snum = int(sl_el.attrib.get("number", "1") or "1")
                            stype = (sl_el.attrib.get("type") or "").lower()
                            if stype == "start":
                                s_starts.append(snum)
                            elif stype == "stop":
                                s_stops.append(snum)
                        art_el = notations.find("articulations")
                        if art_el is not None:
                            for ac in art_el:
                                if ac.tag == "staccato":
                                    arts_n.append("staccato")
                                elif ac.tag == "accent":
                                    arts_n.append("accent")
                                elif ac.tag == "tenuto":
                                    arts_n.append("tenuto")
                                elif ac.tag == "staccatissimo":
                                    arts_n.append("staccatissimo")
                                elif ac.tag == "strong-accent":
                                    arts_n.append("marcato")
                                elif ac.tag == "soft-accent":
                                    arts_n.append("soft-accent")
                                elif ac.tag == "detached-legato":
                                    arts_n.append("detached-legato")
                                elif ac.tag == "breath-mark":
                                    arts_n.append("breath-mark")
                                elif ac.tag == "caesura":
                                    arts_n.append("caesura")
                        tech_el = notations.find("technical")
                        if tech_el is not None:
                            for tc in tech_el:
                                if tc.tag == "up-bow":
                                    arts_n.append("up-bow")
                                elif tc.tag == "down-bow":
                                    arts_n.append("down-bow")
                                elif tc.tag == "harmonic":
                                    if "harmonic" not in arts_n:
                                        arts_n.append("harmonic")
                                elif tc.tag == "fingering" and tc.text:
                                    ft = tc.text.strip()
                                    if ft:
                                        fingerings_n.append(ft)
                                elif tc.tag == "string" and tc.text:
                                    try:
                                        note_string = int(tc.text.strip())
                                    except ValueError:
                                        pass
                                elif tc.tag == "fret" and tc.text:
                                    try:
                                        note_fret = int(tc.text.strip())
                                    except ValueError:
                                        pass
                                elif tc.tag in ("hammer-on", "pull-off"):
                                    htype = (tc.attrib.get("type") or "").strip().lower()
                                    try:
                                        hnum = int(tc.attrib.get("number", "1") or "1")
                                    except ValueError:
                                        hnum = 1
                                    if htype == "start":
                                        hopo_starts_n.append((hnum, tc.tag))
                                    elif htype == "stop":
                                        hopo_stops_n.append(hnum)
                                elif tc.tag == "bend":
                                    ba_txt = tc.findtext("bend-alter")
                                    try:
                                        ba_val = float(ba_txt.strip()) if ba_txt else 1.0
                                    except ValueError:
                                        ba_val = 1.0
                                    is_pre = tc.find("pre-bend") is not None
                                    is_rel = tc.find("release") is not None
                                    note_bend = (ba_val, is_pre, is_rel)
                                elif tc.tag == "sticking" and tc.text:
                                    st_s = tc.text.strip()
                                    if st_s:
                                        note_sticking = st_s
                        orn_el = notations.find("ornaments")
                        if orn_el is not None:
                            if orn_el.find("trill-mark") is not None:
                                arts_n.append("trill")
                            if orn_el.find("mordent") is not None:
                                arts_n.append("mordent")
                            if orn_el.find("inverted-mordent") is not None:
                                arts_n.append("inverted_mordent")
                            if orn_el.find("turn") is not None:
                                arts_n.append("turn")
                            if orn_el.find("inverted-turn") is not None:
                                arts_n.append("inverted_turn")
                            for wl_el in orn_el.findall("wavy-line"):
                                wl_type = (wl_el.attrib.get("type") or "").strip().lower()
                                try:
                                    wl_num = int(wl_el.attrib.get("number", "1") or "1")
                                except ValueError:
                                    wl_num = 1
                                if wl_type == "start":
                                    open_trill_lines[(s, wl_num)] = (m_idx, beat_cursor, wl_el.attrib.get("placement", "above"))
                                elif wl_type == "stop" and (s, wl_num) in open_trill_lines:
                                    sm_wl, sb_wl, pl_wl = open_trill_lines.pop((s, wl_num))
                                    staff_trill_lines[s].append(
                                        TrillLineSpan(
                                            start_measure=sm_wl,
                                            start_beat=sb_wl,
                                            end_measure=m_idx,
                                            end_beat=beat_cursor + dur_beats,
                                            placement=pl_wl,
                                        )
                                    )
                            trem_el = orn_el.find("tremolo")
                            if trem_el is not None:
                                t_type = (trem_el.attrib.get("type") or "single").strip().lower()
                                t_marks = (trem_el.text or "").strip()
                                n_tmarks = int(t_marks) if t_marks in ("1", "2", "3", "4") else 3
                                if t_type == "start":
                                    trem_2n_start = n_tmarks
                                elif t_type == "stop":
                                    trem_2n_stop = True
                                else:
                                    if t_marks in ("1", "2", "3", "4"):
                                        arts_n.append(f"tremolo-{t_marks}")
                                    else:
                                        arts_n.append("tremolo")
                        for gl_el in list(notations.findall("glissando")) + list(notations.findall("slide")):
                            gl_type = (gl_el.attrib.get("type") or "").strip().lower()
                            try:
                                gl_num = int(gl_el.attrib.get("number", "1") or "1")
                            except ValueError:
                                gl_num = 1
                            if gl_type == "start":
                                gl_lt = (gl_el.attrib.get("line-type") or ("wavy" if gl_el.tag == "glissando" else "solid")).strip().lower()
                                gl_txt = (gl_el.text or "").strip()
                                gliss_starts_n.append((gl_num, gl_lt, gl_txt))
                            elif gl_type == "stop":
                                gliss_stops_n.append(gl_num)
                        if notations.find("fermata") is not None:
                            arts_n.append("fermata")
                        arp_el = notations.find("arpeggiate")
                        if arp_el is not None:
                            arp_dir = (arp_el.attrib.get("direction") or "").strip().lower()
                            if arp_dir == "up":
                                arts_n.append("arpeggiate_up")
                            elif arp_dir == "down":
                                arts_n.append("arpeggiate_down")
                            else:
                                arts_n.append("arpeggiate")
                        if notations.find("non-arpeggiate") is not None:
                            arts_n.append("non_arpeggiate")

                    # Lyrics (including melisma <extend/> and <elision> runs)
                    lyrics_list: List[Tuple[int, str]] = []
                    lyric_extends_list: List[Tuple[int, str]] = []
                    lyric_syllabics_map: Dict[int, str] = {}
                    for lyr_el in child.findall("lyric"):
                        l_num_raw = lyr_el.attrib.get("number", "1")
                        try:
                            l_num = int(re.sub(r"[^0-9]", "", l_num_raw) or "1")
                        except ValueError:
                            l_num = 1
                        runs: List[str] = []
                        sylls: List[str] = []
                        for l_ch in lyr_el:
                            if l_ch.tag == "text":
                                t_val = (l_ch.text or "").strip()
                                if t_val:
                                    runs.append(t_val)
                            elif l_ch.tag == "elision":
                                el_val = l_ch.text if l_ch.text is not None else ""
                                runs.append(el_val if el_val else "‿")
                            elif l_ch.tag == "syllabic":
                                s_val = (l_ch.text or "").strip().lower()
                                if s_val:
                                    sylls.append(s_val)
                        l_txt = "".join(runs).strip()
                        syll = sylls[-1] if sylls else "single"
                        if syll not in ("single", "begin", "middle", "end"):
                            syll = "single"
                        if l_txt:
                            lyric_syllabics_map[l_num] = syll
                            if syll in ("begin", "middle"):
                                l_txt = l_txt + "-"
                            lyrics_list.append((l_num, l_txt))
                        ext_el = lyr_el.find("extend")
                        if ext_el is not None:
                            ext_t = (ext_el.attrib.get("type") or "start").strip().lower()
                            lyric_extends_list.append((l_num, ext_t))

                    # Stem direction override
                    stem_txt = (child.findtext("stem") or "").strip().lower()
                    stem_dir: Optional[int] = None
                    if stem_txt == "up":
                        stem_dir = 1
                    elif stem_txt == "down":
                        stem_dir = -1
                    elif stem_txt == "none":
                        stem_dir = 0

                    # If <chord/>, merge into previous NoteEvent (grace or regular) of same (staff, voice)
                    chord_target_map = last_grace_note if is_grace else last_note
                    if is_chord and (s, voice) in chord_target_map:
                        prev = chord_target_map[(s, voice)]
                        if is_grace and grace_slash:
                            prev.grace_slash = True
                        n_prev = len(prev.staff_steps)
                        prev_nhs = list(prev.noteheads) if len(prev.noteheads) == n_prev else [None] * n_prev
                        prev_strs = list(prev.strings) if len(prev.strings) == n_prev else [None] * n_prev
                        prev_frets = list(prev.frets) if len(prev.frets) == n_prev else [None] * n_prev
                        prev_bends = list(prev.bends) if len(prev.bends) == n_prev else [None] * n_prev
                        combined = list(
                            zip(
                                prev.staff_steps,
                                prev.accidentals,
                                prev.courtesy_accidentals,
                                prev.tie_starts,
                                prev.tie_stops,
                                prev.pitches_info,
                                prev_nhs,
                                prev_strs,
                                prev_frets,
                                prev_bends,
                            )
                        )
                        combined.append(
                            (
                                st_step,
                                acc_str,
                                is_courtesy,
                                t_start,
                                t_stop,
                                (letter, octave, alter),
                                nh_str,
                                note_string,
                                note_fret,
                                note_bend,
                            )
                        )
                        combined.sort(key=lambda t: t[0])
                        prev.staff_steps = [c[0] for c in combined]
                        prev.accidentals = [c[1] for c in combined]
                        prev.courtesy_accidentals = [c[2] for c in combined]
                        prev.tie_starts = [c[3] for c in combined]
                        prev.tie_stops = [c[4] for c in combined]
                        prev.pitches_info = [c[5] for c in combined]
                        prev.noteheads = [c[6] for c in combined]
                        prev.strings = [c[7] for c in combined]
                        prev.frets = [c[8] for c in combined]
                        prev.bends = [c[9] for c in combined]
                        if is_unpitched:
                            prev.unpitched = True
                        if is_cue:
                            prev.is_cue = True
                        if note_sticking and not prev.sticking:
                            prev.sticking = note_sticking
                        if fingerings_n:
                            prev.fingerings.extend(fingerings_n)
                        for a in arts_n:
                            if a not in prev.articulations:
                                prev.articulations.append(a)
                        prev.slur_starts.extend(s_starts)
                        prev.slur_stops.extend(s_stops)
                        prev.hopo_starts.extend(hopo_starts_n)
                        prev.hopo_stops.extend(hopo_stops_n)
                        continue

                    dur_kind = _normalize_duration_kind(raw_type)

                    # Explicit beams (beam number="1"), including cross-staff beams within a multi-staff part
                    beam_grp: Optional[int] = None
                    explicit_xstaff_id: Optional[str] = None
                    if not is_grace:
                        b1 = None
                        b1_el = None
                        for bel in child.findall("beam"):
                            if bel.attrib.get("number", "1") == "1":
                                b1 = (bel.text or "").strip().lower()
                                b1_el = bel
                                break
                        if b1 == "begin":
                            for _st_clr in range(1, n_staves + 1):
                                beam_open[(_st_clr, voice)] = None
                            beam_grp = beam_counter
                            beam_open[(s, voice)] = beam_counter
                            beam_open_by_voice[voice] = beam_counter
                            beam_counter += 1
                        elif b1 == "continue":
                            cur_bg = (
                                beam_open_by_voice.get(voice)
                                if (n_staves > 1 and beam_open_by_voice.get(voice) is not None)
                                else beam_open.get((s, voice))
                            )
                            if cur_bg is not None:
                                beam_grp = cur_bg
                                beam_open[(s, voice)] = cur_bg
                                beam_open_by_voice[voice] = cur_bg
                        elif b1 == "end":
                            cur_bg = (
                                beam_open_by_voice.get(voice)
                                if (n_staves > 1 and beam_open_by_voice.get(voice) is not None)
                                else beam_open.get((s, voice))
                            )
                            if cur_bg is not None:
                                beam_grp = cur_bg
                            for _st_clr in range(1, n_staves + 1):
                                beam_open[(_st_clr, voice)] = None
                            beam_open_by_voice[voice] = None
                        else:
                            for _st_clr in range(1, n_staves + 1):
                                beam_open[(_st_clr, voice)] = None
                            beam_open_by_voice[voice] = None

                        if b1_el is not None:
                            raw_xs = (
                                b1_el.attrib.get("xstaff")
                                or b1_el.attrib.get("cross-staff")
                                or b1_el.attrib.get("cross_staff")
                                or ""
                            ).strip()
                            if raw_xs and raw_xs.lower() not in ("false", "0", "no"):
                                if raw_xs.lower() in ("true", "1", "yes"):
                                    xs_tok = beam_grp if beam_grp is not None else beam_counter
                                    explicit_xstaff_id = f"xstaff_p{pid}_m{m_idx}_b{xs_tok}"
                                else:
                                    explicit_xstaff_id = f"xstaff_m{m_idx}_{raw_xs}"

                    ev_n = NoteEvent(
                        staff_steps=[st_step],
                        accidentals=[acc_str],
                        duration_kind=dur_kind,
                        dots=dots,
                        beat_offset=beat_cursor,
                        beam_group=beam_grp,
                        stem_dir=stem_dir,
                        voice=voice,
                        is_grace=is_grace,
                        grace_slash=grace_slash,
                        courtesy_accidentals=[is_courtesy],
                        articulations=arts_n,
                        tie_starts=[t_start],
                        tie_stops=[t_stop],
                        slur_starts=s_starts,
                        slur_stops=s_stops,
                        tuplet_id=t_id,
                        tuplet_actual=t_actual,
                        tuplet_normal=t_normal,
                        tuplet_pos=t_pos,
                        lyrics=lyrics_list,
                        pitches_info=[(letter, octave, alter)],
                        noteheads=[nh_str],
                        unpitched=is_unpitched,
                        strings=[note_string],
                        frets=[note_fret],
                        hopo_starts=hopo_starts_n,
                        hopo_stops=hopo_stops_n,
                        bends=[note_bend],
                        is_cue=is_cue,
                        sticking=note_sticking,
                        fingerings=fingerings_n,
                        lyric_extends=lyric_extends_list,
                        explicit_beam=(beam_grp is not None),
                        xstaff_beam_id=explicit_xstaff_id,
                        lyric_syllabics=lyric_syllabics_map,
                    )
                    if beam_grp is not None:
                        beam_members.setdefault(beam_grp, []).append((s, ev_n))
                    ev_idx_here = len(events_by_staff[s])
                    events_by_staff[s].append(ev_n)
                    if trem_2n_start is not None:
                        open_tremolos[(s, voice)] = (m_idx, ev_idx_here, trem_2n_start)
                    if trem_2n_stop and (s, voice) in open_tremolos:
                        sm_tr, sei_tr, mk_tr = open_tremolos.pop((s, voice))
                        staff_tremolo_spans[s].append(
                            TremoloSpan(
                                start_measure=sm_tr,
                                start_event_idx=sei_tr,
                                end_measure=m_idx,
                                end_event_idx=ev_idx_here,
                                marks=mk_tr,
                                voice=voice,
                            )
                        )
                    for gl_num, gl_lt, gl_txt in gliss_starts_n:
                        open_glissandos[(s, gl_num)] = (m_idx, ev_idx_here, st_step, gl_lt, gl_txt, voice)
                    for gl_num in gliss_stops_n:
                        if (s, gl_num) in open_glissandos:
                            sm_g, sei_g, ss_g, lt_g, txt_g, v_g = open_glissandos.pop((s, gl_num))
                            staff_glissandos[s].append(
                                GlissandoSpan(
                                    start_measure=sm_g,
                                    start_event_idx=sei_g,
                                    start_step=ss_g,
                                    end_measure=m_idx,
                                    end_event_idx=ev_idx_here,
                                    end_step=st_step,
                                    line_type=lt_g,
                                    text=txt_g,
                                    voice=v_g,
                                )
                            )
                    if is_grace:
                        last_grace_note[(s, voice)] = ev_n
                    else:
                        last_grace_note.pop((s, voice), None)
                        last_note[(s, voice)] = ev_n
                        beat_cursor += dur_beats

            # Auto-close any implicit <time-modification> tuplets still open at end of measure
            for (ts_s, _ts_v), cur_tup in list(tuplet_active.items()):
                if cur_tup is not None and cur_tup[3]:
                    cur_tid = cur_tup[0]
                    for prev_ev in reversed(events_by_staff[ts_s]):
                        if getattr(prev_ev, "tuplet_id", None) == cur_tid:
                            if getattr(prev_ev, "tuplet_pos", None) != "start":
                                prev_ev.tuplet_pos = "stop"
                            break

            # Tag any beam group whose notes span >= 2 staves as a cross-staff beam (xstaff)
            for bg_id, members in beam_members.items():
                if len({st_num for st_num, _ in members}) >= 2:
                    xs_id = f"xstaff_p{pid}_m{m_idx}_b{bg_id}"
                    for _, ev_m in members:
                        if ev_m.xstaff_beam_id is None:
                            ev_m.xstaff_beam_id = xs_id

            # Finalize measure per staff
            for s in range(1, n_staves + 1):
                evs = events_by_staff[s]
                _assign_auto_beams(evs, active_ts[s])
                md = MeasureData(
                    number=m_num,
                    clef=active_clef[s],
                    key_fifths=active_key[s],
                    time_sig=active_ts[s],
                    time_symbol=active_ts_sym[s],
                    clef_change=clef_change[s],
                    key_change=key_change[s],
                    time_change=time_change[s],
                    barline=right_barline,
                    events=evs,
                    left_barline=left_barline,
                    multi_bar_rest=multi_bar_rest[s],
                    mid_changes=mid_changes[s],
                    dynamics=dynamics[s],
                    tempos=tempos[s],
                    harmonies=harmonies[s],
                    rehearsals=rehearsals[s],
                    figured_bass=figured_bass[s],
                    navigations=navigations[s],
                    measure_repeat=measure_repeat[s],
                    volta=volta_for_measure[s] or open_volta.get(s),
                    staff_lines=active_staff_lines[s],
                    transpose=measure_transpose[s],
                    inst_change=measure_inst_change[s],
                    start_clef=meas_start_clef[s],
                    slash_style=active_slash[s],
                    slash_use_stems=active_slash_use_stems[s],
                    staff_hidden=measure_staff_hidden[s],
                    implicit=is_implicit,
                )
                resolve_polyphony_and_collisions(md)
                staff_measures[s].append(md)

        # Close any dangling open voltas (e.g. unclosed 2nd ending) to their start measure
        # so they never stretch across the remainder of the score.
        for s_v, vb_open in list(open_volta.items()):
            vb_open.end_measure = vb_open.start_measure
            vb_open.closed_right = False
            for mi_v in range(vb_open.start_measure + 1, len(staff_measures[s_v])):
                if staff_measures[s_v][mi_v].volta is vb_open:
                    staff_measures[s_v][mi_v].volta = None
        open_volta.clear()

        # Close any dangling open pedals / ottavas at the end of the part
        last_m_idx = max(0, len(xml_measures) - 1)
        for s_ped, (okind, sm, sb, oline, osign, opl, otext) in list(open_pedals.items()):
            last_ts = active_ts.get(s_ped, (4, 4))
            end_beat = last_ts[0] * (4.0 / max(1, last_ts[1]))
            staff_pedals[s_ped].append(
                PedalSpan(
                    kind=okind,
                    start_measure=sm,
                    start_beat=sb,
                    end_measure=last_m_idx,
                    end_beat=end_beat,
                    line=oline,
                    sign=osign,
                    placement=opl,
                    text=otext,
                )
            )
        open_pedals.clear()

        for (s_ot, _onum), (okind, osize_open, sm, sb, opl) in list(open_ottavas.items()):
            last_ts = active_ts.get(s_ot, (4, 4))
            end_beat = last_ts[0] * (4.0 / max(1, last_ts[1]))
            staff_ottavas[s_ot].append(
                OttavaSpan(
                    kind=okind,
                    size=osize_open,
                    start_measure=sm,
                    start_beat=sb,
                    end_measure=last_m_idx,
                    end_beat=end_beat,
                    placement=opl,
                )
            )
        open_ottavas.clear()

        for s in range(1, n_staves + 1):
            if staff_ottavas[s]:
                _apply_ottava_visual_transposition(staff_measures[s], staff_ottavas[s], staff_glissandos[s])
                for md in staff_measures[s]:
                    resolve_polyphony_and_collisions(md)
            staff_measures[s], old_to_new_idx = _collapse_multi_bar_rests(staff_measures[s])
            if old_to_new_idx:
                for sp_list in (
                    staff_hairpins[s],
                    staff_ottavas[s],
                    staff_pedals[s],
                    staff_tremolo_spans[s],
                    staff_trill_lines[s],
                    staff_glissandos[s],
                ):
                    for sp_obj in sp_list:
                        sp_obj.start_measure = old_to_new_idx.get(sp_obj.start_measure, sp_obj.start_measure)
                        sp_obj.end_measure = old_to_new_idx.get(sp_obj.end_measure, sp_obj.end_measure)
                vb_remapped: Dict[int, VoltaBracket] = {}
                for md in staff_measures[s]:
                    vb = md.volta
                    if vb is not None:
                        vb_id = id(vb)
                        if vb_id not in vb_remapped:
                            vb_remapped[vb_id] = VoltaBracket(
                                text=vb.text,
                                start_measure=old_to_new_idx.get(vb.start_measure, vb.start_measure),
                                end_measure=old_to_new_idx.get(vb.end_measure, vb.end_measure),
                                closed_right=vb.closed_right,
                                number=vb.number,
                            )
                        md.volta = vb_remapped[vb_id]
            if staff_has_unpitched.get(s, False):
                for md in staff_measures[s]:
                    if md.clef == "G-2":
                        md.clef = "percussion-2"
            label = pname if n_staves == 1 else f"{pname} (Staff {s})"
            pd = PartData(
                name=label,
                staff_index=len(parsed_parts),
                measures=staff_measures[s],
                brace_group=p_brace,
                bracket_group=p_bracket,
                barline_group=p_barline_grp,
                hairpins=staff_hairpins[s],
                ottavas=staff_ottavas[s],
                pedals=staff_pedals[s],
                tremolo_spans=staff_tremolo_spans[s],
                trill_lines=staff_trill_lines[s],
                glissandos=staff_glissandos[s],
                staff_lines=active_staff_lines[s],
                staff_tunings=active_staff_tunings[s],
                abbreviation=pabbr,
                raw_part_name=pname,
                source_part_id=(pid.strip() or None) if isinstance(pid, str) else None,
            )
            _resolve_part_ties_and_slurs(pd)
            parsed_parts.append(pd)

    return ParsedScore(
        title=title,
        source_path=source_path,
        parts=parsed_parts,
        work_title=work_title_raw,
        work_number=work_number_raw,
        movement_title=movement_title_raw,
        movement_number=movement_number_raw,
        creators=creators,
        rights=rights,
        credits=credits,
        hide_empty_staves=hide_empty_staves,
    )


def _collapse_multi_bar_rests(measures: List[MeasureData]) -> Tuple[List[MeasureData], Dict[int, int]]:
    """Collapse ``N - 1`` trailing whole-rest measures after a ``<multiple-rest>N</multiple-rest>`` bar.

    Preserves tempo markings, rehearsal marks, and terminal/double/repeat barlines from
    the collapsed trailing bars onto the multi-bar rest measure, and returns an
    ``old_to_new_idx`` mapping for remapping measure-indexed spanners.
    """
    if not measures:
        return measures, {}
    collapsed: List[MeasureData] = []
    old_to_new_idx: Dict[int, int] = {}
    i = 0
    n = len(measures)
    while i < n:
        md = measures[i]
        new_idx = len(collapsed)
        collapsed.append(md)
        old_to_new_idx[i] = new_idx
        mr_n = int(getattr(md, "multi_bar_rest", 0) or 0)
        if mr_n > 1:
            to_skip = mr_n - 1
            j = i + 1
            while to_skip > 0 and j < n:
                nxt = measures[j]
                has_notes = any(isinstance(ev, NoteEvent) for ev in nxt.events)
                if (
                    has_notes
                    or (int(getattr(nxt, "multi_bar_rest", 0) or 0) > 1)
                    or nxt.clef_change
                    or nxt.key_change
                    or nxt.time_change
                    or nxt.left_barline not in ("none", "single", "")
                ):
                    break
                # Preserve furniture from collapsed bar onto the multi-bar rest
                if nxt.tempos:
                    existing_t = {(t.beat_offset, t.text) for t in md.tempos}
                    for t in nxt.tempos:
                        if (t.beat_offset, t.text) not in existing_t:
                            md.tempos.append(t)
                if nxt.rehearsals:
                    existing_r = {(r.beat_offset, r.text) for r in md.rehearsals}
                    for r in nxt.rehearsals:
                        if (r.beat_offset, r.text) not in existing_r:
                            md.rehearsals.append(r)
                if nxt.barline and nxt.barline != "single":
                    md.barline = nxt.barline
                old_to_new_idx[j] = new_idx
                j += 1
                to_skip -= 1
            i = j
        else:
            i += 1
    return collapsed, old_to_new_idx


def _resolve_mxl_rootfile(zf: zipfile.ZipFile) -> Optional[str]:
    """Return the root MusicXML entry inside an ``.mxl`` archive via ``META-INF/container.xml``."""
    names = zf.namelist()
    norm_to_orig: Dict[str, str] = {}
    lower_to_orig: Dict[str, str] = {}
    for n in names:
        norm = n.replace("\\", "/").lstrip("/")
        norm_to_orig[norm] = n
        lower_to_orig[norm.lower()] = n

    container_name = lower_to_orig.get("meta-inf/container.xml")
    if container_name is not None:
        try:
            c_root = _parse_xml_root(zf.read(container_name))
            for el in c_root.iter():
                if "}" in el.tag:
                    el.tag = el.tag.split("}", 1)[1]
            rootfiles = [rf for rf in c_root.iter("rootfile") if rf.attrib.get("full-path")]
            # Prefer MusicXML media-type entries when multiple rootfiles exist
            rootfiles.sort(
                key=lambda rf: (
                    0 if "musicxml" in (rf.attrib.get("media-type") or "").lower() else 1,
                )
            )
            for rf in rootfiles:
                fp = str(rf.attrib.get("full-path") or "").strip().replace("\\", "/").lstrip("/")
                if not fp:
                    continue
                if fp in norm_to_orig:
                    return norm_to_orig[fp]
                if fp.lower() in lower_to_orig:
                    return lower_to_orig[fp.lower()]
        except Exception:
            pass

    for n in names:
        norm = n.replace("\\", "/").lstrip("/")
        if norm.lower().endswith((".musicxml", ".xml")) and not norm.upper().startswith("META-INF/"):
            return n
    return None


def _parse_musicxml(path: Path) -> ParsedScore:
    if path.suffix.lower() == ".mxl":
        xml_bytes: Optional[bytes] = None
        with zipfile.ZipFile(path, "r") as zf:
            entry_name = _resolve_mxl_rootfile(zf)
            if entry_name is not None:
                xml_bytes = zf.read(entry_name)
        if xml_bytes is None:
            raise ValueError(f"No MusicXML document found inside {path}")
    else:
        xml_bytes = path.read_bytes()
    return _parse_musicxml_xml(xml_bytes, str(path))


# ---------------------------------------------------------------------------
# MuseScore (.mscx / .mscz) XML Parser (MuseScore 3 & 4, Zero Binary)
# ---------------------------------------------------------------------------


def _mscx_clef_code(raw: Optional[str], staff_lines: int = 5) -> str:
    if not raw:
        return "G-2"
    r = raw.strip().upper()
    if r == "NONE":
        return "none"
    if r in ("T-4", "T-5", "T-6", "T-7", "T-8"):
        return r
    if "TAB" in r:
        return f"T-{max(4, min(8, int(staff_lines)))}"
    if "PERC" in r:
        return "percussion-2"
    if "15MB" in r:
        return "F-4-15mb" if r.startswith("F") else "G-2-15mb"
    if "15MA" in r:
        return "F-4-15ma" if r.startswith("F") else "G-2-15ma"
    if "8VB" in r:
        return "F-4-8vb" if r.startswith("F") else "G-2-8vb"
    if "8VA" in r:
        return "F-4-8va" if r.startswith("F") else "G-2-8va"
    if r.startswith("F3"):
        return "F-3"
    if r.startswith("F"):
        return "F-4"
    if r.startswith("C1"):
        return "C-1"
    if r.startswith("C2"):
        return "C-2"
    if r.startswith("C4"):
        return "C-4"
    if r.startswith("C"):
        return "C-3"
    return "G-2"


def _normalize_mscx_notehead(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip().lower()
    if s in ("cross", "x", "nh-x"):
        return "x"
    if s in ("xcircle", "circle-x", "circled-x", "circlex", "nh-circle-x"):
        return "circle-x"
    if s in ("diamond", "slash", "triangle", "square", "normal"):
        return s
    return None


def _mscx_articulation_name(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip().lower()
    if "staccatissimo" in s:
        return "staccatissimo"
    if "portato" in s or "detached" in s:
        return "detached-legato"
    if "staccato" in s:
        return "staccato"
    if "marcato" in s:
        return "marcato"
    if "accent" in s or "sforzato" in s:
        return "accent"
    if "tenuto" in s:
        return "tenuto"
    if "fermata" in s:
        return "fermata"
    if "upbow" in s or "up-bow" in s or "up_bow" in s:
        return "up-bow"
    if "downbow" in s or "down-bow" in s or "down_bow" in s:
        return "down-bow"
    if "trill" in s:
        return "trill"
    if "mordent" in s:
        return "inverted_mordent" if ("upper" in s or "invert" in s or "prall" in s) else "mordent"
    if "turn" in s:
        return "inverted_turn" if "invert" in s else "turn"
    if "tremolo" in s:
        return "tremolo"
    if "arpeggio" in s or "arpeggiate" in s:
        return "arpeggiate"
    return None


def _parse_mscx_xml(xml_bytes: bytes, source_path: str) -> ParsedScore:
    root = ET.fromstring(xml_bytes)
    score_el = root.find("Score")
    if score_el is None:
        score_el = root

    title = Path(source_path).stem
    work_title: Optional[str] = None
    work_number: Optional[str] = None
    movement_title: Optional[str] = None
    movement_number: Optional[str] = None
    subtitle_meta: Optional[str] = None
    creators: List[Tuple[str, str]] = []
    rights: List[str] = []
    credits: List[ScoreCredit] = []

    for meta in score_el.findall("metaTag"):
        mname = (meta.attrib.get("name") or "").strip()
        mval = (meta.text or "").strip()
        if not mval:
            continue
        if mname == "workTitle":
            work_title = mval
            title = mval
        elif mname == "workNumber":
            work_number = mval
        elif mname == "movementTitle":
            movement_title = mval
            if work_title is None:
                title = mval
        elif mname == "movementNumber":
            movement_number = mval
        elif mname == "composer":
            if ("composer", mval) not in creators:
                creators.append(("composer", mval))
        elif mname in ("lyricist", "poet"):
            if ("lyricist", mval) not in creators:
                creators.append(("lyricist", mval))
        elif mname == "arranger":
            if ("arranger", mval) not in creators:
                creators.append(("arranger", mval))
        elif mname == "copyright":
            if mval not in rights:
                rights.append(mval)
        elif mname == "subtitle":
            subtitle_meta = mval

    for vbox in score_el.findall(".//VBox"):
        for t_el in vbox.findall("Text"):
            style_raw = (t_el.findtext("style") or "").strip().lower()
            txt_node = t_el.find("text")
            raw_t = "".join(txt_node.itertext()) if txt_node is not None else ""
            txt = _strip_xml_tags(raw_t)
            if not txt:
                continue
            fs_val = _opt_float(t_el.findtext("size"))
            is_bold = (t_el.findtext("bold") or "").strip().lower() in ("1", "true", "yes")
            is_italic = (t_el.findtext("italic") or "").strip().lower() in ("1", "true", "yes")
            align_raw = (t_el.findtext("align") or "").strip().lower()
            halign = None
            valign = None
            if align_raw:
                for tok in align_raw.split(","):
                    tok = tok.strip()
                    if tok in ("left", "center", "right"):
                        halign = tok
                    elif tok in ("top", "middle", "bottom", "baseline"):
                        valign = tok
            credits.append(
                ScoreCredit(
                    text=txt,
                    credit_type=style_raw or None,
                    page=1,
                    halign=halign,
                    valign=valign,
                    font_style="italic" if is_italic else None,
                    font_weight="bold" if is_bold else None,
                    font_size=fs_val,
                )
            )
            if style_raw == "title":
                if work_title is None:
                    work_title = txt
                if title == Path(source_path).stem:
                    title = txt
            elif style_raw == "composer":
                if ("composer", txt) not in creators:
                    creators.append(("composer", txt))
            elif style_raw in ("lyricist", "poet"):
                if ("lyricist", txt) not in creators:
                    creators.append(("lyricist", txt))
            elif style_raw == "arranger":
                if ("arranger", txt) not in creators:
                    creators.append(("arranger", txt))
            elif style_raw == "copyright":
                if txt not in rights:
                    rights.append(txt)

    if subtitle_meta and not any((c.credit_type or "").lower() == "subtitle" for c in credits):
        credits.append(ScoreCredit(text=subtitle_meta, credit_type="subtitle", page=1))

    hide_empty_el = score_el.find("Style/hideEmptyStaves")
    hide_empty_staves = bool(
        hide_empty_el is not None
        and (hide_empty_el.text or "").strip().lower() in ("1", "true", "yes")
    )

    # Map staff id -> (part_name, short_name, default_clef, brace_group, staff_lines, drum_map, source_part_id)
    staff_meta: Dict[str, Tuple[str, str, str, Optional[int], int, Dict[int, Tuple[int, Optional[str], Optional[int]]], Optional[str]]] = {}
    brace_counter = 0
    for p_idx, part_el in enumerate(score_el.findall("Part")):
        p_src_id = (part_el.attrib.get("id") or "").strip() or f"mscx_part_{p_idx}"
        track_name = (
            part_el.findtext("trackName")
            or part_el.findtext("Instrument/trackName")
            or part_el.findtext("Instrument/longName")
            or f"Part {p_idx + 1}"
        ).strip()
        short_name = _strip_xml_tags(
            part_el.findtext("shortName")
            or part_el.findtext("Instrument/shortName")
            or ""
        )
        p_staves = part_el.findall("Staff")
        bg: Optional[int] = None
        if len(p_staves) >= 2:
            bg = brace_counter
            brace_counter += 1

        # Parse <Instrument><Drum pitch="..."> map for percussion staves
        part_drum_map: Dict[int, Tuple[int, Optional[str], Optional[int]]] = {}
        inst_el = part_el.find("Instrument")
        if inst_el is not None:
            for drum_el in inst_el.findall("Drum"):
                p_attr = drum_el.attrib.get("pitch")
                if not p_attr:
                    continue
                try:
                    d_pitch = int(p_attr.strip())
                except ValueError:
                    continue
                try:
                    d_line = int((drum_el.findtext("line") or "4").strip())
                except ValueError:
                    d_line = 4
                d_head = _normalize_mscx_notehead(drum_el.findtext("head"))
                d_sdir_raw = (drum_el.findtext("stemDirection") or "").strip().lower()
                d_sdir: Optional[int] = 1 if d_sdir_raw == "up" else (-1 if d_sdir_raw == "down" else None)
                part_drum_map[d_pitch] = (d_line, d_head, d_sdir)

        for s_pos, st_el in enumerate(p_staves):
            sid = st_el.attrib.get("id", str(len(staff_meta) + 1))
            st_type_el = st_el.find("StaffType")
            st_lines = 5
            st_group = ""
            if st_type_el is not None:
                st_group = (st_type_el.attrib.get("group") or "").strip().lower()
                lines_txt = st_type_el.findtext("lines")
                if lines_txt:
                    try:
                        st_lines = max(1, min(8, int(lines_txt.strip())))
                    except ValueError:
                        st_lines = 5
            def_clef_el = st_el.find("defaultClef")
            if def_clef_el is not None and def_clef_el.text:
                def_clef = _mscx_clef_code(def_clef_el.text, staff_lines=st_lines)
            elif st_group == "tablature":
                def_clef = f"T-{max(4, min(8, st_lines))}"
            elif st_group == "percussion" or part_drum_map:
                def_clef = "percussion-2"
            elif len(p_staves) >= 2 and s_pos == 1:
                def_clef = "F-4"
            else:
                def_clef = "G-2"
            staff_meta[sid] = (track_name, short_name, def_clef, bg, st_lines, part_drum_map, p_src_id)

    parsed_parts: List[PartData] = []
    for s_idx, staff_el in enumerate(score_el.findall("Staff")):
        sid = staff_el.attrib.get("id", str(s_idx + 1))
        part_name, short_name, active_clef, brace_group, active_staff_lines, drum_map, source_part_id = staff_meta.get(
            sid, (f"Staff {s_idx + 1}", "", "G-2", None, 5, {}, None)
        )
        active_key = 0
        active_ts = (4, 4)
        active_ts_sym: Optional[str] = None
        measures_out: List[MeasureData] = []
        part_hairpins: List[HairpinSpan] = []
        part_ottavas: List[OttavaSpan] = []
        part_pedals: List[PedalSpan] = []

        # Open spanners across measures in this staff
        open_hairpin: Optional[Tuple[str, int, float, str]] = None
        open_ottava: Optional[Tuple[str, int, int, float, str]] = None
        open_pedal: Optional[Tuple[str, int, float, bool, bool, str, Optional[str]]] = None
        open_volta: Optional[VoltaBracket] = None
        slur_id_counter = 1
        pending_slur_starts: Dict[int, List[int]] = {}  # voice -> list of slur ids
        pending_slur_stops: Dict[int, List[int]] = {}   # voice -> list of slur ids
        active_slur_stack: List[int] = []
        tuplet_counter = 1

        xml_measures = staff_el.findall("Measure")
        for m_idx, m_el in enumerate(xml_measures):
            clef_change = False
            key_change = False
            time_change = False
            meas_start_clef_m = active_clef
            is_irregular_m = m_el.find("irregular") is not None
            barline = "single"
            left_barline = "none"
            multi_bar_rest = 0
            measure_repeat = 0
            events: List[ScoreEvent] = []
            mid_changes: List[MidMeasureChange] = []
            dynamics: List[DynamicEvent] = []
            tempos: List[TempoEvent] = []
            volta_for_m: Optional[VoltaBracket] = open_volta

            # MuseScore 3/4 repeat barlines on <Measure>
            if m_el.find("startRepeat") is not None:
                left_barline = "repeat_left"
            if m_el.find("endRepeat") is not None:
                barline = "repeat_right"

            # Multi-measure rest count
            mmr_txt = m_el.findtext("multiMeasureRest")
            if mmr_txt:
                try:
                    mmr_val = int(mmr_txt.strip())
                    if mmr_val > 1:
                        multi_bar_rest = mmr_val
                except ValueError:
                    pass

            voices = m_el.findall("voice")
            voice_containers = voices if voices else [m_el]

            for v_idx, container in enumerate(voice_containers):
                voice_num = min(4, v_idx + 1)
                beat_cursor = 0.0
                seen_in_voice = False
                pending_fermata = False
                pending_sticking: Optional[str] = None
                active_tuplet: Optional[Tuple[int, int, int, bool]] = None  # (tid, actual, normal, is_first)

                for child in container:
                    tag = child.tag

                    if tag == "location":
                        beat_cursor = max(0.0, beat_cursor + _parse_fraction_beats(child.findtext("fractions")))

                    elif tag == "Clef":
                        ctype = (
                            child.findtext("concertClefType")
                            or child.findtext("transposingClefType")
                            or child.findtext("subtype")
                        )
                        new_clef = _mscx_clef_code(ctype, staff_lines=active_staff_lines)
                        if seen_in_voice and beat_cursor > 1e-4:
                            if new_clef != active_clef:
                                mid_changes.append(MidMeasureChange(beat_cursor, "clef", new_clef))
                                active_clef = new_clef
                        else:
                            if new_clef != active_clef:
                                clef_change = m_idx > 0
                                active_clef = new_clef
                                meas_start_clef_m = new_clef

                    elif tag == "KeySig":
                        acc_txt = child.findtext("accidental") or child.findtext("concertKey")
                        if acc_txt is not None:
                            try:
                                new_key = max(-7, min(7, int(acc_txt)))
                                if seen_in_voice and beat_cursor > 1e-4:
                                    if new_key != active_key:
                                        mid_changes.append(MidMeasureChange(beat_cursor, "key", new_key))
                                        active_key = new_key
                                else:
                                    if new_key != active_key:
                                        key_change = m_idx > 0
                                        active_key = new_key
                            except ValueError:
                                pass

                    elif tag == "TimeSig":
                        sn = child.findtext("sigN")
                        sd = child.findtext("sigD")
                        ts_sub = (child.findtext("subtype") or "").strip().lower()
                        new_ts_sym: Optional[str] = None
                        if ts_sub in ("1", "common", "c"):
                            new_ts_sym = "common"
                        elif ts_sub in ("2", "cut", "alla-breve", "c|"):
                            new_ts_sym = "cut"
                        if sn and sd:
                            try:
                                new_ts = (int(sn), int(sd))
                                if seen_in_voice and beat_cursor > 1e-4:
                                    if new_ts != active_ts or new_ts_sym != active_ts_sym:
                                        mid_changes.append(
                                            MidMeasureChange(beat_cursor, "time", (new_ts[0], new_ts[1], new_ts_sym))
                                        )
                                        active_ts = new_ts
                                        active_ts_sym = new_ts_sym
                                else:
                                    if new_ts != active_ts or new_ts_sym != active_ts_sym:
                                        time_change = m_idx > 0
                                        active_ts = new_ts
                                        active_ts_sym = new_ts_sym
                            except ValueError:
                                pass

                    elif tag == "BarLine":
                        sub = (child.findtext("subtype") or "").lower()
                        if "end" in sub or "final" in sub:
                            barline = "final"
                        elif "double" in sub:
                            barline = "double"
                        elif "start-repeat" in sub:
                            left_barline = "repeat_left"
                        elif "repeat" in sub:
                            barline = "repeat_right"

                    elif tag == "Dynamic":
                        sub = (child.findtext("subtype") or "").strip()
                        if sub:
                            pl = (child.findtext("placement") or "below").strip().lower()
                            dynamics.append(DynamicEvent(beat_offset=beat_cursor, text=sub, placement=pl))

                    elif tag in ("Tempo", "StaffText"):
                        txt_node = child.find("text")
                        raw_txt = "".join(txt_node.itertext()) if txt_node is not None else ""
                        txt = _strip_xml_tags(raw_txt)
                        if txt:
                            pl_raw = (child.findtext("placement") or "").strip().lower()
                            pl = pl_raw if pl_raw in ("above", "below") else "above"
                            t_kind = "tempo" if (tag == "Tempo" or _is_tempo_words(txt)) else "words"
                            is_it = (child.findtext("italic") or "").strip().lower() in ("1", "true", "yes")
                            is_bd = (child.findtext("bold") or "").strip().lower() in ("1", "true", "yes")
                            tempos.append(
                                TempoEvent(
                                    beat_offset=beat_cursor,
                                    text=txt,
                                    placement=pl,
                                    kind=t_kind,
                                    font_style="italic" if is_it else None,
                                    font_weight="bold" if is_bd else None,
                                )
                            )

                    elif tag == "Fermata":
                        pending_fermata = True

                    elif tag == "Sticking":
                        st_txt = _strip_xml_tags(child.findtext("text") or "")
                        if st_txt:
                            pending_sticking = st_txt

                    elif tag == "MeasureRepeat":
                        seen_in_voice = True
                        mrep_sub = (child.findtext("subtype") or "1").strip()
                        try:
                            mrep_v = int(mrep_sub)
                        except ValueError:
                            mrep_v = 1
                        measure_repeat = max(1, min(4, mrep_v))
                        beat_cursor += active_ts[0] * (4.0 / max(1, active_ts[1]))

                    elif tag == "Tuplet":
                        try:
                            actual = int(child.findtext("actualNotes") or "3")
                            normal = int(child.findtext("normalNotes") or "2")
                        except ValueError:
                            actual, normal = 3, 2
                        active_tuplet = (tuplet_counter, actual, normal, True)
                        tuplet_counter += 1

                    elif tag == "endTuplet":
                        if active_tuplet is not None:
                            # Mark last event in this tuplet as 'stop'
                            tid = active_tuplet[0]
                            for prev_ev in reversed(events):
                                if getattr(prev_ev, "tuplet_id", None) == tid:
                                    prev_ev.tuplet_pos = "stop"
                                    break
                            active_tuplet = None

                    elif tag == "Spanner":
                        stype = child.attrib.get("type", "")
                        has_next = child.find("next") is not None
                        has_prev = child.find("prev") is not None

                        if stype == "Slur":
                            if has_next and not has_prev:
                                new_sid = slur_id_counter
                                slur_id_counter += 1
                                active_slur_stack.append(new_sid)
                                pending_slur_starts.setdefault(voice_num, []).append(new_sid)
                            elif has_prev and not has_next:
                                end_sid = active_slur_stack.pop() if active_slur_stack else slur_id_counter
                                pending_slur_stops.setdefault(voice_num, []).append(end_sid)

                        elif stype == "HairPin":
                            if has_next and not has_prev:
                                hp_el = child.find("HairPin")
                                hp_sub = (hp_el.findtext("subtype") if hp_el is not None else "0") or "0"
                                hp_kind = "diminuendo" if hp_sub.strip() in ("1", "3", "diminuendo") else "crescendo"
                                hp_pl = (hp_el.findtext("placement") if hp_el is not None else "below") or "below"
                                open_hairpin = (hp_kind, m_idx, beat_cursor, hp_pl)
                            elif has_prev and not has_next and open_hairpin is not None:
                                wkind, sm, sb, wpl = open_hairpin
                                part_hairpins.append(
                                    HairpinSpan(
                                        kind=wkind,
                                        start_measure=sm,
                                        start_beat=sb,
                                        end_measure=m_idx,
                                        end_beat=beat_cursor,
                                        placement=wpl,
                                    )
                                )
                                open_hairpin = None

                        elif stype == "Ottava":
                            if has_next and not has_prev:
                                ot_el = child.find("Ottava")
                                ot_sub = ((ot_el.findtext("subtype") if ot_el is not None else "8va") or "8va").strip().lower()
                                ot_size = 15 if "15" in ot_sub else 8
                                ot_kind = "up" if ("vb" in ot_sub or "mb" in ot_sub) else "down"
                                ot_pl = "below" if ot_kind == "up" else "above"
                                open_ottava = (ot_kind, ot_size, m_idx, beat_cursor, ot_pl)
                            elif has_prev and not has_next and open_ottava is not None:
                                okind, osize, sm, sb, opl = open_ottava
                                part_ottavas.append(
                                    OttavaSpan(
                                        kind=okind,
                                        size=osize,
                                        start_measure=sm,
                                        start_beat=sb,
                                        end_measure=m_idx,
                                        end_beat=beat_cursor,
                                        placement=opl,
                                    )
                                )
                                open_ottava = None

                        elif stype == "Pedal":
                            ped_el = child.find("Pedal")
                            ped_begin_raw = _strip_xml_tags((ped_el.findtext("beginText") if ped_el is not None else None) or "")
                            ped_begin = ped_begin_raw.lower()
                            ped_sub = ((ped_el.findtext("subtype") if ped_el is not None else None) or "").strip().lower()
                            ped_line_vis = ((ped_el.findtext("lineVisible") if ped_el is not None else None) or "1").strip().lower()
                            ped_pl_raw = ((ped_el.findtext("placement") if ped_el is not None else None) or "below").strip().lower()
                            ped_pl = ped_pl_raw if ped_pl_raw in ("above", "below") else "below"
                            ped_text = ped_begin_raw or None
                            p_line = ped_line_vis not in ("0", "false", "no")
                            p_sign = ("ped" in ped_begin) or (ped_begin == "") or ("sost" in ped_begin) or ("una" in ped_begin)
                            if "sost" in ped_begin or "sost" in ped_sub:
                                p_kind = "sostenuto"
                            elif "una" in ped_begin or "soft" in ped_sub or "una" in ped_sub:
                                p_kind = "una-corda"
                            else:
                                p_kind = "sustain"
                            if has_prev and open_pedal is not None:
                                okind, sm, sb, oline, osign, opl, otext = open_pedal
                                part_pedals.append(
                                    PedalSpan(
                                        kind=okind,
                                        start_measure=sm,
                                        start_beat=sb,
                                        end_measure=m_idx,
                                        end_beat=beat_cursor,
                                        line=oline,
                                        sign=osign,
                                        placement=opl,
                                        text=otext,
                                    )
                                )
                                open_pedal = None
                            if has_next:
                                open_pedal = (p_kind, m_idx, beat_cursor, p_line, p_sign, ped_pl, ped_text)

                        elif stype == "Volta":
                            if has_next and not has_prev:
                                if open_volta is not None and m_idx > open_volta.start_measure:
                                    open_volta.end_measure = m_idx - 1
                                    open_volta.closed_right = False
                                v_el = child.find("Volta")
                                v_txt = _strip_xml_tags(
                                    (v_el.findtext("beginText") if v_el is not None else None) or "1."
                                ) or "1."
                                v_endings = (v_el.findtext("endings") if v_el is not None else None) or ""
                                v_num = v_endings.strip() or (re.sub(r"[^0-9,]", "", v_txt).strip(",") or "1")
                                end_hook = (v_el.findtext("endHookType") if v_el is not None else None) or ""
                                closed_r = end_hook.strip() != "0"
                                open_volta = VoltaBracket(
                                    text=v_txt,
                                    start_measure=m_idx,
                                    end_measure=m_idx,
                                    closed_right=closed_r,
                                    number=v_num,
                                )
                                volta_for_m = open_volta
                            elif has_prev and not has_next and open_volta is not None:
                                if beat_cursor > 1e-4:
                                    open_volta.end_measure = m_idx
                                    volta_for_m = open_volta
                                else:
                                    open_volta.end_measure = max(open_volta.start_measure, m_idx - 1)
                                    if volta_for_m is open_volta and m_idx > open_volta.start_measure:
                                        volta_for_m = None
                                open_volta = None

                    elif tag == "Rest":
                        seen_in_voice = True
                        raw_dur = child.findtext("durationType") or "quarter"
                        dots = int(child.findtext("dots") or "0")
                        is_mr = raw_dur.strip().lower() == "measure"
                        dur_kind = "whole" if is_mr else _normalize_duration_kind(raw_dur)
                        small_el_r = child.find("small")
                        is_cue_r = small_el_r is not None and (small_el_r.text or "").strip().lower() not in ("0", "false", "no")

                        t_id: Optional[int] = None
                        t_act: Optional[int] = None
                        t_norm: Optional[int] = None
                        t_pos: Optional[str] = None
                        if active_tuplet is not None:
                            t_id, t_act, t_norm, is_first = active_tuplet
                            t_pos = "start" if is_first else "middle"
                            active_tuplet = (t_id, t_act, t_norm, False)

                        r_arts: List[str] = []
                        if pending_fermata:
                            r_arts.append("fermata")
                            pending_fermata = False

                        ev_r = RestEvent(
                            duration_kind=dur_kind,
                            dots=dots,
                            beat_offset=beat_cursor,
                            is_measure_rest=is_mr,
                            voice=voice_num,
                            multi_measure_count=multi_bar_rest if is_mr else 0,
                            articulations=r_arts,
                            tuplet_id=t_id,
                            tuplet_actual=t_act,
                            tuplet_normal=t_norm,
                            tuplet_pos=t_pos,
                            is_cue=is_cue_r,
                        )
                        events.append(ev_r)
                        beat_cursor += (
                            active_ts[0] * (4.0 / active_ts[1]) if is_mr else ev_r.beats
                        )

                    elif tag == "Chord":
                        seen_in_voice = True
                        raw_dur = child.findtext("durationType") or "quarter"
                        dots = int(child.findtext("dots") or "0")
                        dur_kind = _normalize_duration_kind(raw_dur)
                        small_el_c = child.find("small")
                        is_cue_c = small_el_c is not None and (small_el_c.text or "").strip().lower() not in ("0", "false", "no")

                        is_acciaccatura = child.find("acciaccatura") is not None
                        is_appoggiatura = child.find("appoggiatura") is not None
                        is_grace = is_acciaccatura or is_appoggiatura or any(
                            child.find(g) is not None for g in ("grace4", "grace8", "grace16", "grace32")
                        )

                        # Articulations & ornaments on Chord
                        arts_c: List[str] = []
                        if pending_fermata:
                            arts_c.append("fermata")
                            pending_fermata = False
                        for art_el in child.findall("Articulation"):
                            aname = _mscx_articulation_name(art_el.findtext("subtype"))
                            if aname and aname not in arts_c:
                                arts_c.append(aname)
                        for orn_el in child.findall("Ornament"):
                            oname = _mscx_articulation_name(orn_el.findtext("subtype"))
                            if oname and oname not in arts_c:
                                arts_c.append(oname)
                        if child.find("Fermata") is not None and "fermata" not in arts_c:
                            arts_c.append("fermata")

                        # Lyrics on Chord
                        lyrics_c: List[Tuple[int, str]] = []
                        lyric_syllabics_c: Dict[int, str] = {}
                        for lyr_el in child.findall("Lyrics"):
                            no_txt = lyr_el.findtext("no") or "0"
                            try:
                                vno = int(no_txt) + 1
                            except ValueError:
                                vno = 1
                            l_txt = _strip_xml_tags(lyr_el.findtext("text") or "")
                            syll = (lyr_el.findtext("syllabic") or "single").strip().lower()
                            if syll not in ("single", "begin", "middle", "end"):
                                syll = "single"
                            if l_txt:
                                lyric_syllabics_c[vno] = syll
                                if syll in ("begin", "middle"):
                                    l_txt += "-"
                                lyrics_c.append((vno, l_txt))

                        # Stem direction override
                        sdir_txt = (child.findtext("StemDirection") or "").strip().lower()
                        stem_dir: Optional[int] = None
                        if sdir_txt == "up":
                            stem_dir = 1
                        elif sdir_txt == "down":
                            stem_dir = -1
                        elif sdir_txt == "none":
                            stem_dir = 0

                        # Tuplet assignment
                        t_id = None
                        t_act = None
                        t_norm = None
                        t_pos = None
                        if active_tuplet is not None and not is_grace:
                            t_id, t_act, t_norm, is_first = active_tuplet
                            t_pos = "start" if is_first else "middle"
                            active_tuplet = (t_id, t_act, t_norm, False)

                        # Sticking on Chord (or preceding <Sticking> element)
                        chord_sticking = pending_sticking
                        pending_sticking = None
                        ch_st_el = child.find("Sticking")
                        if ch_st_el is not None:
                            ch_st_txt = _strip_xml_tags(ch_st_el.findtext("text") or "")
                            if ch_st_txt:
                                chord_sticking = ch_st_txt

                        # Notes in Chord
                        note_tuples: List[Tuple[int, Optional[str], bool, bool, bool, Tuple[str, int, int], Optional[str]]] = []
                        chord_unpitched = False
                        for note_el in child.findall("Note"):
                            note_small_el = note_el.find("small")
                            if note_small_el is not None and (note_small_el.text or "").strip().lower() not in ("0", "false", "no"):
                                is_cue_c = True
                            p_txt = note_el.findtext("pitch")
                            t_txt = note_el.findtext("tpc")
                            if p_txt is None:
                                continue
                            midi_p = int(p_txt)
                            tpc = int(t_txt) if t_txt is not None else None
                            nh_str = _normalize_mscx_notehead(
                                note_el.findtext("head") or note_el.findtext("headGroup")
                            )
                            if drum_map and midi_p in drum_map:
                                d_line, d_head, d_sdir = drum_map[midi_p]
                                st = 2 * (active_staff_lines - 1) - d_line
                                if active_clef == "G-2":
                                    active_clef = "percussion-2"
                                letter, octave = _staff_step_to_letter_octave(st, active_clef)
                                alter = 0
                                chord_unpitched = True
                                if nh_str is None and d_head is not None:
                                    nh_str = d_head
                                if stem_dir is None and d_sdir is not None:
                                    stem_dir = d_sdir
                            else:
                                letter, octave, alter = _mscx_pitch_tpc_to_letter_octave_alter(midi_p, tpc)
                                st = _diatonic_to_staff_step(letter, octave, active_clef)

                            acc_el = note_el.find("Accidental")
                            acc_str: Optional[str] = None
                            is_courtesy = False
                            if acc_el is not None:
                                acc_str = _normalize_accidental(acc_el.findtext("subtype"))
                                br_txt = (acc_el.findtext("bracket") or "0").strip()
                                is_courtesy = br_txt in ("1", "2", "parentheses")

                            t_start = False
                            t_stop = False
                            for sp_el in note_el.findall("Spanner"):
                                if sp_el.attrib.get("type") == "Tie":
                                    if sp_el.find("next") is not None:
                                        t_start = True
                                    if sp_el.find("prev") is not None:
                                        t_stop = True

                            note_tuples.append((st, acc_str, is_courtesy, t_start, t_stop, (letter, octave, alter), nh_str))

                        if note_tuples:
                            note_tuples.sort(key=lambda t: t[0])
                            s_starts = pending_slur_starts.pop(voice_num, [])
                            s_stops = pending_slur_stops.pop(voice_num, [])
                            ev_n = NoteEvent(
                                staff_steps=[nt[0] for nt in note_tuples],
                                accidentals=[nt[1] for nt in note_tuples],
                                duration_kind=dur_kind,
                                dots=dots,
                                beat_offset=beat_cursor,
                                stem_dir=stem_dir,
                                voice=voice_num,
                                is_grace=is_grace,
                                grace_slash=is_acciaccatura,
                                courtesy_accidentals=[nt[2] for nt in note_tuples],
                                articulations=arts_c,
                                tie_starts=[nt[3] for nt in note_tuples],
                                tie_stops=[nt[4] for nt in note_tuples],
                                slur_starts=s_starts,
                                slur_stops=s_stops,
                                tuplet_id=t_id,
                                tuplet_actual=t_act,
                                tuplet_normal=t_norm,
                                tuplet_pos=t_pos,
                                lyrics=lyrics_c,
                                pitches_info=[nt[5] for nt in note_tuples],
                                noteheads=[nt[6] for nt in note_tuples],
                                unpitched=chord_unpitched,
                                is_cue=is_cue_c,
                                sticking=chord_sticking,
                                lyric_syllabics=lyric_syllabics_c,
                            )
                            events.append(ev_n)
                            if not is_grace:
                                beat_cursor += ev_n.beats

            _assign_auto_beams(events, active_ts)
            if m_idx == len(xml_measures) - 1 and barline == "single":
                barline = "final"

            md = MeasureData(
                number=m_idx + 1,
                clef=active_clef,
                key_fifths=active_key,
                time_sig=active_ts,
                time_symbol=active_ts_sym,
                clef_change=clef_change,
                key_change=key_change,
                time_change=time_change,
                barline=barline,
                events=events,
                left_barline=left_barline,
                multi_bar_rest=multi_bar_rest,
                mid_changes=mid_changes,
                dynamics=dynamics,
                tempos=tempos,
                measure_repeat=measure_repeat,
                volta=volta_for_m,
                staff_lines=active_staff_lines,
                start_clef=meas_start_clef_m,
                implicit=is_irregular_m,
            )
            resolve_polyphony_and_collisions(md)
            measures_out.append(md)

        if open_volta is not None:
            open_volta.end_measure = open_volta.start_measure
            open_volta.closed_right = False
            for mi_v in range(open_volta.start_measure + 1, len(measures_out)):
                if measures_out[mi_v].volta is open_volta:
                    measures_out[mi_v].volta = None
            open_volta = None

        if open_pedal is not None and measures_out:
            okind, sm, sb, oline, osign, opl, otext = open_pedal
            last_m = len(measures_out) - 1
            last_ts = measures_out[last_m].time_sig
            last_beats = last_ts[0] * (4.0 / max(1, last_ts[1]))
            part_pedals.append(
                PedalSpan(
                    kind=okind,
                    start_measure=sm,
                    start_beat=sb,
                    end_measure=last_m,
                    end_beat=last_beats,
                    line=oline,
                    sign=osign,
                    placement=opl,
                    text=otext,
                )
            )
            open_pedal = None

        if open_ottava is not None and measures_out:
            okind, osize, sm, sb, opl = open_ottava
            last_m = len(measures_out) - 1
            last_ts = measures_out[last_m].time_sig
            last_beats = last_ts[0] * (4.0 / max(1, last_ts[1]))
            part_ottavas.append(
                OttavaSpan(
                    kind=okind,
                    size=osize,
                    start_measure=sm,
                    start_beat=sb,
                    end_measure=last_m,
                    end_beat=last_beats,
                    placement=opl,
                )
            )
            open_ottava = None

        if part_ottavas:
            _apply_ottava_visual_transposition(measures_out, part_ottavas)
            for md in measures_out:
                resolve_polyphony_and_collisions(md)

        pd = PartData(
            name=part_name,
            staff_index=s_idx,
            measures=measures_out,
            brace_group=brace_group,
            hairpins=part_hairpins,
            ottavas=part_ottavas,
            pedals=part_pedals,
            staff_lines=active_staff_lines,
            abbreviation=short_name,
            raw_part_name=part_name,
            source_part_id=source_part_id,
        )
        _resolve_part_ties_and_slurs(pd)
        parsed_parts.append(pd)

    return ParsedScore(
        title=title,
        source_path=source_path,
        parts=parsed_parts,
        hide_empty_staves=hide_empty_staves,
        work_title=work_title,
        work_number=work_number,
        movement_title=movement_title,
        movement_number=movement_number,
        creators=creators,
        rights=rights,
        credits=credits,
    )


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _parse_score_cached(resolved_path: str, mtime_ns: int, file_size: int) -> ParsedScore:
    """Internal LRU-cached score parser keyed by (resolved path, mtime_ns, size)."""
    _ = (mtime_ns, file_size)
    p = Path(resolved_path)
    ext = p.suffix.lower()
    if ext == ".mscx":
        return _parse_mscx_xml(p.read_bytes(), str(p))
    if ext == ".mscz":
        with zipfile.ZipFile(p, "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith(".mscx"):
                    return _parse_mscx_xml(zf.read(name), str(p))
        raise ValueError(f"No .mscx file found inside {p}")
    if ext in (".musicxml", ".xml", ".mxl"):
        return _parse_musicxml(p)
    raise ValueError(f"Unsupported score extension: {ext}")


def parse_score(path: Union[str, Path]) -> ParsedScore:
    """Parse a `.musicxml`, `.xml`, `.mxl`, `.mscx`, or `.mscz` score into a `ParsedScore`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Score file not found: {p}")
    st = p.stat()
    cached = _parse_score_cached(str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    out = copy.deepcopy(cached)
    out.source_path = str(p)
    return out


# ---------------------------------------------------------------------------
# MusicXML Export Helper (per-system slices from .musicxml/.mxl/.mscx/.mscz)
# ---------------------------------------------------------------------------


_STANDARD_MXML_DYNAMICS = frozenset(
    {
        "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
        "f", "ff", "fff", "ffff", "fffff", "ffffff",
        "mp", "mf", "sf", "sfp", "sfpp", "fp",
        "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp",
    }
)

_ARTICULATION_TO_MXML: Dict[str, str] = {
    "staccato": "staccato",
    "accent": "accent",
    "tenuto": "tenuto",
    "staccatissimo": "staccatissimo",
    "marcato": "strong-accent",
    "strong-accent": "strong-accent",
    "soft-accent": "soft-accent",
    "soft_accent": "soft-accent",
    "detached-legato": "detached-legato",
    "detached_legato": "detached-legato",
    "breath-mark": "breath-mark",
    "breath": "breath-mark",
    "caesura": "caesura",
}

_METRONOME_EXPORT_RE = re.compile(
    r"(?:(?<!\w)([bwhqestx])(\.{0,2})(?!\w)|(\U0001d157\U0001d165|\U0001d158\U0001d165\U0001d16e|\U0001d158\U0001d165\U0001d16f|\U0001d158\U0001d165|[𝅜𝅝𝅗𝅥♩𝅘𝅥♪𝅘𝅥𝅮𝅘𝅥𝅯𝅘𝅥𝅰𝅘𝅥𝅱])(\.{0,2}))"
    r"\s*=\s*"
    r"(?:((?:(?:ca\.?|c\.?|circa)\s*)?\d+(?:\s*[-–—]\s*\d+)?)|(?:(?<!\w)([bwhqestx])(\.{0,2})(?!\w)|(\U0001d157\U0001d165|\U0001d158\U0001d165\U0001d16e|\U0001d158\U0001d165\U0001d16f|\U0001d158\U0001d165|[𝅜𝅝𝅗𝅥♩𝅘𝅥♪𝅘𝅥𝅮𝅘𝅥𝅯𝅘𝅥𝅰𝅘𝅥𝅱])(\.{0,2})))"
)

_METRONOME_SYM_TO_UNIT: Dict[str, str] = {
    "b": "breve",
    "𝅜": "breve",
    "w": "whole",
    "𝅝": "whole",
    "h": "half",
    "𝅗𝅥": "half",
    "\U0001d157\U0001d165": "half",
    "q": "quarter",
    "♩": "quarter",
    "𝅘𝅥": "quarter",
    "\U0001d158\U0001d165": "quarter",
    "e": "eighth",
    "♪": "eighth",
    "𝅘𝅥𝅮": "eighth",
    "\U0001d158\U0001d165\U0001d16e": "eighth",
    "s": "16th",
    "𝅘𝅥𝅯": "16th",
    "\U0001d158\U0001d165\U0001d16f": "16th",
    "t": "32nd",
    "𝅘𝅥𝅰": "32nd",
    "x": "64th",
    "𝅘𝅥𝅱": "64th",
}

_TECHNICAL_TO_MXML: Dict[str, str] = {
    "up-bow": "up-bow",
    "up_bow": "up-bow",
    "down-bow": "down-bow",
    "down_bow": "down-bow",
    "harmonic": "harmonic",
}

_ORNAMENT_TO_MXML: Dict[str, str] = {
    "trill": "trill-mark",
    "trill-mark": "trill-mark",
    "mordent": "mordent",
    "inverted_mordent": "inverted-mordent",
    "inverted-mordent": "inverted-mordent",
    "turn": "turn",
    "inverted_turn": "inverted-turn",
    "inverted-turn": "inverted-turn",
}


def _emit_direction_el(
    parent: ET.Element,
    kind: str,
    payload: Any,
    placement: str = "below",
    staff_num: Optional[int] = None,
) -> None:
    dir_el = ET.SubElement(parent, "direction")
    if placement in ("above", "below"):
        dir_el.set("placement", placement)
    dt = ET.SubElement(dir_el, "direction-type")
    if kind == "dynamics":
        dyn_el = ET.SubElement(dt, "dynamics")
        raw = str(payload).strip()
        low = raw.lower()
        if low in _STANDARD_MXML_DYNAMICS:
            ET.SubElement(dyn_el, low)
        else:
            ET.SubElement(dyn_el, "other-dynamics").text = raw
    elif kind == "wedge":
        wtype, wnum = payload
        w_el = ET.SubElement(dt, "wedge", type=str(wtype))
        if wnum is not None:
            w_el.set("number", str(wnum))
    elif kind == "octave-shift":
        otype, osize, onum = payload
        o_el = ET.SubElement(dt, "octave-shift", type=str(otype), size=str(osize))
        if onum is not None:
            o_el.set("number", str(onum))
    elif kind == "pedal":
        ptext: Optional[str] = None
        if len(payload) == 5:
            ptype, pline, psign, pkind, ptext = payload
        elif len(payload) == 4:
            ptype, pline, psign, pkind = payload
        else:
            ptype, pline, psign = payload
            pkind = "sustain"
        p_el = ET.SubElement(dt, "pedal", type=str(ptype))
        if pkind == "sostenuto":
            p_el.set("sostenuto", "yes")
        elif pkind == "una-corda":
            p_el.set("soft", "yes")
        p_el.set("line", "yes" if pline else "no")
        p_el.set("sign", "yes" if psign else "no")
        if ptext and ptype in ("start", "change"):
            p_el.text = str(ptext)
    elif kind in ("segno", "coda"):
        ET.SubElement(dt, kind)
    elif kind == "other-direction":
        if isinstance(payload, tuple) and len(payload) == 3:
            od_t, od_fs, od_fw = payload
        else:
            od_t, od_fs, od_fw = str(payload), None, None
        od_el = ET.SubElement(dt, "other-direction")
        if od_fs:
            od_el.set("font-style", str(od_fs))
        if od_fw:
            od_el.set("font-weight", str(od_fw))
        od_el.text = str(od_t)
    elif kind == "words":
        if isinstance(payload, tuple) and len(payload) == 3:
            raw_t, w_fs, w_fw = payload
            raw_t = str(raw_t)
        else:
            raw_t, w_fs, w_fw = str(payload), None, None
        m_met = _METRONOME_EXPORT_RE.search(raw_t)
        if m_met is not None:
            ascii_sym, ascii_dot, uni_sym, uni_dot, bpm_str, rhs_a_sym, rhs_a_dot, rhs_u_sym, rhs_u_dot = m_met.groups()
            sym = ascii_sym or uni_sym or "q"
            lhs_dots = ascii_dot or uni_dot or ""
            rhs_sym = rhs_a_sym or rhs_u_sym or ""
            rhs_dots = rhs_a_dot or rhs_u_dot or ""
            prefix = raw_t[: m_met.start()].strip()
            suffix = raw_t[m_met.end() :].strip()
            has_parens = False
            if prefix.endswith("(") and suffix.startswith(")"):
                prefix = prefix[:-1].strip()
                suffix = suffix[1:].strip()
                has_parens = True
            extra_words = " ".join(p for p in (prefix, suffix) if p).strip()
            if extra_words:
                w_el = ET.SubElement(dt, "words")
                if w_fs:
                    w_el.set("font-style", str(w_fs))
                if w_fw:
                    w_el.set("font-weight", str(w_fw))
                w_el.text = extra_words
                dt = ET.SubElement(dir_el, "direction-type")
            met_el = ET.SubElement(dt, "metronome")
            if has_parens:
                met_el.set("parentheses", "yes")
            ET.SubElement(met_el, "beat-unit").text = _METRONOME_SYM_TO_UNIT.get(sym, "quarter")
            for _ in range(len(lhs_dots)):
                ET.SubElement(met_el, "beat-unit-dot")
            if bpm_str:
                ET.SubElement(met_el, "per-minute").text = bpm_str.strip()
            elif rhs_sym:
                ET.SubElement(met_el, "beat-unit").text = _METRONOME_SYM_TO_UNIT.get(rhs_sym, "quarter")
                for _ in range(len(rhs_dots)):
                    ET.SubElement(met_el, "beat-unit-dot")
        else:
            w_el = ET.SubElement(dt, "words")
            if w_fs:
                w_el.set("font-style", str(w_fs))
            if w_fw:
                w_el.set("font-weight", str(w_fw))
            w_el.text = raw_t
    elif kind == "rehearsal":
        reh_text, reh_enc = payload
        r_el = ET.SubElement(dt, "rehearsal")
        if reh_enc and reh_enc != "auto":
            r_el.set("enclosure", str(reh_enc))
        r_el.text = str(reh_text)
    if staff_num is not None:
        ET.SubElement(dir_el, "staff").text = str(int(staff_num))


def _append_clef_el(attr_el: ET.Element, clef_code: str, staff_num: Optional[int] = None) -> None:
    base_c = base_clef_code(clef_code)
    c_el = ET.SubElement(attr_el, "clef")
    if staff_num is not None:
        c_el.set("number", str(int(staff_num)))
    if base_c == "none":
        ET.SubElement(c_el, "sign").text = "none"
        return
    if "-" in base_c:
        sign, line = base_c.split("-", 1)
    else:
        sign, line = base_c, "2"
    if sign == "T":
        ET.SubElement(c_el, "sign").text = "TAB"
        ET.SubElement(c_el, "line").text = line
    else:
        ET.SubElement(c_el, "sign").text = sign
        ET.SubElement(c_el, "line").text = line
    shift = clef_octave_shift(clef_code)
    if shift != 0:
        ET.SubElement(c_el, "clef-octave-change").text = str(shift)


def _append_notations_el(
    note_el: ET.Element,
    tie_stop: bool = False,
    tie_start: bool = False,
    slur_stops: Optional[List[int]] = None,
    slur_starts: Optional[List[int]] = None,
    tuplet_pos: Optional[str] = None,
    articulations: Optional[List[str]] = None,
    string_num: Optional[int] = None,
    fret_num: Optional[int] = None,
    hopo_starts: Optional[List[Tuple[int, str]]] = None,
    hopo_stops: Optional[List[int]] = None,
    bend: Optional[Tuple[float, bool, bool]] = None,
    sticking: Optional[str] = None,
    fingerings: Optional[Sequence[str]] = None,
    wavy_lines: Optional[Sequence[Tuple[str, int, str]]] = None,
    tremolo_2n: Optional[Sequence[Tuple[str, int]]] = None,
    glissandos: Optional[Sequence[Tuple[str, str, int, str, str]]] = None,
) -> None:
    arts_in = articulations or []
    mxml_arts: List[str] = []
    mxml_tech: List[str] = []
    mxml_orns: List[str] = []
    tremolo_marks: List[str] = []
    has_fermata = False
    has_arpeggiate = False
    arp_direction: Optional[str] = None
    has_non_arpeggiate = False

    for a in arts_in:
        a_norm = a.strip().lower()
        if a_norm in _ARTICULATION_TO_MXML:
            tag = _ARTICULATION_TO_MXML[a_norm]
            if tag not in mxml_arts:
                mxml_arts.append(tag)
        elif a_norm in _TECHNICAL_TO_MXML:
            tag = _TECHNICAL_TO_MXML[a_norm]
            if tag not in mxml_tech:
                mxml_tech.append(tag)
        elif a_norm in _ORNAMENT_TO_MXML:
            tag = _ORNAMENT_TO_MXML[a_norm]
            if tag not in mxml_orns:
                mxml_orns.append(tag)
        elif a_norm == "tremolo":
            tremolo_marks.append("3")
        elif a_norm.startswith("tremolo-"):
            marks = a_norm.split("-", 1)[1].strip()
            tremolo_marks.append(marks if marks.isdigit() else "3")
        elif a_norm == "fermata":
            has_fermata = True
        elif a_norm in ("arpeggiate", "arpeggiate_up", "arpeggiate_down"):
            has_arpeggiate = True
            if a_norm == "arpeggiate_up":
                arp_direction = "up"
            elif a_norm == "arpeggiate_down":
                arp_direction = "down"
        elif a_norm == "non_arpeggiate":
            has_non_arpeggiate = True

    s_stops = slur_stops or []
    s_starts = slur_starts or []
    ho_starts = hopo_starts or []
    ho_stops = hopo_stops or []
    fings = [str(f).strip() for f in (fingerings or ()) if str(f).strip()]
    wl_list = list(wavy_lines or ())
    t2_list = list(tremolo_2n or ())
    gl_list = list(glissandos or ())
    has_tuplet = tuplet_pos in ("start", "stop")
    has_tech = bool(
        mxml_tech
        or string_num is not None
        or fret_num is not None
        or ho_starts
        or ho_stops
        or bend is not None
        or (sticking and str(sticking).strip())
        or fings
    )

    if not (
        tie_stop
        or tie_start
        or s_stops
        or s_starts
        or has_tuplet
        or mxml_arts
        or has_tech
        or mxml_orns
        or tremolo_marks
        or wl_list
        or t2_list
        or gl_list
        or has_fermata
        or has_arpeggiate
        or has_non_arpeggiate
    ):
        return

    not_el = ET.SubElement(note_el, "notations")
    if tie_stop:
        ET.SubElement(not_el, "tied", type="stop")
    if tie_start:
        ET.SubElement(not_el, "tied", type="start")
    for sid in s_stops:
        ET.SubElement(not_el, "slur", type="stop", number=str(sid))
    for sid in s_starts:
        ET.SubElement(not_el, "slur", type="start", number=str(sid))
    if has_tuplet:
        ET.SubElement(not_el, "tuplet", type=str(tuplet_pos), number="1")
    for g_tag, g_type, g_num, g_lt, g_txt in gl_list:
        g_el = ET.SubElement(not_el, g_tag, type=str(g_type), number=str(int(g_num)))
        if g_type == "start" and g_lt:
            g_el.set("line-type", str(g_lt))
        if g_type == "start" and g_txt:
            g_el.text = g_txt
    if mxml_arts:
        a_el = ET.SubElement(not_el, "articulations")
        for tag in mxml_arts:
            ET.SubElement(a_el, tag)
    if has_tech:
        t_el = ET.SubElement(not_el, "technical")
        for tag in mxml_tech:
            ET.SubElement(t_el, tag)
        if string_num is not None:
            ET.SubElement(t_el, "string").text = str(int(string_num))
        if fret_num is not None:
            ET.SubElement(t_el, "fret").text = str(int(fret_num))
        for hnum, hkind in ho_starts:
            htag = "pull-off" if "pull" in str(hkind).lower() else "hammer-on"
            ho_el = ET.SubElement(t_el, htag, type="start", number=str(int(hnum)))
            ho_el.text = "P" if htag == "pull-off" else "H"
        for hnum in ho_stops:
            ET.SubElement(t_el, "hammer-on", type="stop", number=str(int(hnum)))
        if bend is not None:
            ba_val, is_pre, is_rel = bend
            b_el = ET.SubElement(t_el, "bend")
            ET.SubElement(b_el, "bend-alter").text = str(ba_val)
            if is_pre:
                ET.SubElement(b_el, "pre-bend")
            if is_rel:
                ET.SubElement(b_el, "release")
        if sticking and str(sticking).strip():
            ET.SubElement(t_el, "sticking").text = str(sticking).strip()
        for fg in fings:
            ET.SubElement(t_el, "fingering").text = fg
    if mxml_orns or tremolo_marks or wl_list or t2_list:
        o_el = ET.SubElement(not_el, "ornaments")
        for tag in mxml_orns:
            ET.SubElement(o_el, tag)
        for marks in tremolo_marks:
            tr_el = ET.SubElement(o_el, "tremolo", type="single")
            tr_el.text = marks
        for t2_type, t2_marks in t2_list:
            tr2_el = ET.SubElement(o_el, "tremolo", type=str(t2_type))
            tr2_el.text = str(int(t2_marks))
        for wl_type, wl_num, wl_pl in wl_list:
            wl_el = ET.SubElement(o_el, "wavy-line", type=str(wl_type), number=str(int(wl_num)))
            if wl_type == "start" and wl_pl in ("above", "below"):
                wl_el.set("placement", wl_pl)
    if has_fermata:
        ET.SubElement(not_el, "fermata")
    if has_arpeggiate:
        arp_out = ET.SubElement(not_el, "arpeggiate")
        if arp_direction in ("up", "down"):
            arp_out.set("direction", arp_direction)
    if has_non_arpeggiate:
        ET.SubElement(not_el, "non-arpeggiate")


def select_parts_with_brace_guard(
    all_parts: Sequence[PartData],
    max_parts: Optional[int],
) -> List[PartData]:
    """Slice ``all_parts`` to ``max_parts`` without splitting a contiguous ``brace_group``."""
    if max_parts is None:
        return list(all_parts)
    lim = int(max_parts)
    parts = list(all_parts[:lim])
    if 0 < lim < len(all_parts) and parts:
        cut_bg = getattr(all_parts[lim], "brace_group", None)
        if cut_bg is not None and getattr(parts[-1], "brace_group", None) == cut_bg:
            trimmed = list(parts)
            while trimmed and getattr(trimmed[-1], "brace_group", None) == cut_bg:
                trimmed.pop()
            if trimmed:
                parts = trimmed
            else:
                ext_idx = lim
                while ext_idx < len(all_parts) and getattr(all_parts[ext_idx], "brace_group", None) == cut_bg:
                    parts.append(all_parts[ext_idx])
                    ext_idx += 1
    return parts


def export_score_to_musicxml(
    score: ParsedScore,
    out_path: Union[str, Path],
    measure_range: Optional[Tuple[int, int]] = None,
    max_parts: Optional[int] = 52,
    style: Optional[Dict[str, Any]] = None,
    part_indices: Optional[Sequence[int]] = None,
) -> Path:
    """Export a `ParsedScore` (or 0-based `[start, end)` measure slice) to MusicXML 3.1 Partwise."""
    divisions = 480  # MuseScore native division: cleanly divides 2,3,4,5,6,8,12,16,32
    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    if getattr(score, "work_number", None):
        ET.SubElement(work, "work-number").text = str(score.work_number)
    work_title_out = (
        score.work_title if getattr(score, "work_title", None) is not None else score.title
    )
    ET.SubElement(work, "work-title").text = work_title_out
    if getattr(score, "movement_number", None):
        ET.SubElement(root, "movement-number").text = str(score.movement_number)
    if getattr(score, "movement_title", None):
        ET.SubElement(root, "movement-title").text = str(score.movement_title)
    creators_out = list(getattr(score, "creators", ()) or ())
    rights_out = list(getattr(score, "rights", ()) or ())
    eff_hide_empty_out = bool(
        getattr(score, "hide_empty_staves", False)
        or (style is not None and style.get("hide_empty_staves", False))
    )
    if creators_out or rights_out or eff_hide_empty_out:
        ident_el = ET.SubElement(root, "identification")
        for role, cname in creators_out:
            if not cname:
                continue
            cr_el = ET.SubElement(ident_el, "creator")
            if role:
                cr_el.set("type", str(role))
            cr_el.text = str(cname)
        for r_txt in rights_out:
            if r_txt:
                ET.SubElement(ident_el, "rights").text = str(r_txt)
        if eff_hide_empty_out:
            misc_el = ET.SubElement(ident_el, "miscellaneous")
            mf_el = ET.SubElement(misc_el, "miscellaneous-field", name="hideEmptyStaves")
            mf_el.text = "1"
    for cred in (getattr(score, "credits", ()) or ()):
        if not getattr(cred, "text", None):
            continue
        c_el = ET.SubElement(root, "credit")
        if getattr(cred, "page", None) is not None:
            c_el.set("page", str(int(cred.page)))
        if getattr(cred, "credit_type", None):
            ET.SubElement(c_el, "credit-type").text = str(cred.credit_type)
        cw_el = ET.SubElement(c_el, "credit-words")
        if getattr(cred, "default_x", None) is not None:
            cw_el.set("default-x", str(cred.default_x))
        if getattr(cred, "default_y", None) is not None:
            cw_el.set("default-y", str(cred.default_y))
        if getattr(cred, "justify", None):
            cw_el.set("justify", str(cred.justify))
        if getattr(cred, "halign", None):
            cw_el.set("halign", str(cred.halign))
        if getattr(cred, "valign", None):
            cw_el.set("valign", str(cred.valign))
        if getattr(cred, "font_style", None):
            cw_el.set("font-style", str(cred.font_style))
        if getattr(cred, "font_weight", None):
            cw_el.set("font-weight", str(cred.font_weight))
        if getattr(cred, "font_size", None) is not None:
            fs = cred.font_size
            if isinstance(fs, float) and fs.is_integer():
                cw_el.set("font-size", str(int(fs)))
            else:
                cw_el.set("font-size", str(fs))
        cw_el.text = str(cred.text)

    if part_indices is not None:
        parts_to_export = [
            score.parts[int(i)]
            for i in part_indices
            if 0 <= int(i) < len(score.parts)
        ]
    else:
        parts_to_export = select_parts_with_brace_guard(score.parts, max_parts)

    # Re-merge contiguous same-brace_group PartData staves by (source_part_id, brace_group)
    # (e.g. Piano RH/LH) back into a single multi-staff <part><staves>N</staves>,
    # falling back to (brace_group, raw_part_name) only when source_part_id is None.
    exported_part_groups: List[List[PartData]] = []
    for part in parts_to_export:
        bg = getattr(part, "brace_group", None)
        src_pid = getattr(part, "source_part_id", None)
        rname = getattr(part, "raw_part_name", None)
        if exported_part_groups and bg is not None:
            prev_grp = exported_part_groups[-1]
            prev_p = prev_grp[-1]
            if getattr(prev_p, "brace_group", None) == bg:
                prev_src_pid = getattr(prev_p, "source_part_id", None)
                if src_pid is not None or prev_src_pid is not None:
                    if src_pid is not None and prev_src_pid is not None and src_pid == prev_src_pid:
                        prev_grp.append(part)
                        continue
                elif (
                    rname is not None
                    and str(rname).strip() != ""
                    and getattr(prev_p, "raw_part_name", None) == rname
                ):
                    prev_grp.append(part)
                    continue
        exported_part_groups.append([part])

    rep_parts = [grp[0] for grp in exported_part_groups]
    part_list = ET.SubElement(root, "part-list")
    # Build contiguous <part-group> spans for bracket, brace, and barline groups (>= 2 parts).
    group_spans: List[Tuple[int, int, str, bool]] = []
    for attr_name, sym_name in (("bracket_group", "bracket"), ("brace_group", "brace"), ("barline_group", "none")):
        cur_gid: Optional[int] = None
        g_start = 0
        for idx_p, pt in enumerate(rep_parts):
            gid = getattr(pt, attr_name, None)
            if gid != cur_gid:
                if cur_gid is not None and idx_p - g_start >= 2:
                    has_bar = any(getattr(rep_parts[k], "barline_group", None) is not None for k in range(g_start, idx_p))
                    group_spans.append((g_start, idx_p - 1, sym_name, has_bar))
                cur_gid = gid
                g_start = idx_p
        if cur_gid is not None and len(rep_parts) - g_start >= 2:
            has_bar = any(getattr(rep_parts[k], "barline_group", None) is not None for k in range(g_start, len(rep_parts)))
            group_spans.append((g_start, len(rep_parts) - 1, sym_name, has_bar))
    # Deduplicate standalone barline-only spans already covered by an identical brace/bracket span.
    covered_spans = {(s, e) for s, e, sym, _ in group_spans if sym != "none"}
    filtered_groups: List[Tuple[int, int, str, bool, int]] = []
    grp_num = 1
    for s, e, sym, has_bar in group_spans:
        if sym == "none" and (s, e) in covered_spans:
            continue
        filtered_groups.append((s, e, sym, has_bar, grp_num))
        grp_num += 1

    for p_idx, part in enumerate(rep_parts):
        for gs, ge, sym, has_bar, gnum in filtered_groups:
            if gs == p_idx:
                pg_s = ET.SubElement(part_list, "part-group", type="start", number=str(gnum))
                ET.SubElement(pg_s, "group-symbol").text = sym
                ET.SubElement(pg_s, "group-barline").text = "yes" if (has_bar or sym == "none") else "no"
        sp = ET.SubElement(part_list, "score-part", id=f"P{p_idx + 1}")
        ET.SubElement(sp, "part-name").text = getattr(part, "raw_part_name", None) or part.name
        part_abbr = (getattr(part, "abbreviation", "") or "").strip()
        if part_abbr:
            ET.SubElement(sp, "part-abbreviation").text = part_abbr
        for gs, ge, sym, has_bar, gnum in reversed(filtered_groups):
            if ge == p_idx:
                ET.SubElement(part_list, "part-group", type="stop", number=str(gnum))

    acc_to_mxml = {
        "sharp": "sharp",
        "flat": "flat",
        "natural": "natural",
        "double_sharp": "double-sharp",
        "double_flat": "flat-flat",
        "quarter_sharp": "quarter-sharp",
        "quarter_flat": "quarter-flat",
        "three_quarters_sharp": "three-quarters-sharp",
        "three_quarters_flat": "three-quarters-flat",
    }

    bar_style_map = {
        "double": "light-light",
        "final": "light-heavy",
    }

    for p_idx, staff_parts in enumerate(exported_part_groups):
        n_staves = len(staff_parts)
        part_el = ET.SubElement(root, "part", id=f"P{p_idx + 1}")

        meas_slices: List[List[MeasureData]] = []
        if measure_range is not None:
            m_start, m_end = int(measure_range[0]), int(measure_range[1])
            n_target = max(0, m_end - m_start)
            slice_start = m_start
            for part in staff_parts:
                meas_slice: List[MeasureData] = []
                last_clef = part.measures[m_start - 1].clef if (0 < m_start <= len(part.measures)) else (part.measures[0].clef if part.measures else "G-2")
                last_key = part.measures[m_start - 1].key_fifths if (0 < m_start <= len(part.measures)) else (part.measures[0].key_fifths if part.measures else 0)
                last_ts = part.measures[m_start - 1].time_sig if (0 < m_start <= len(part.measures)) else (part.measures[0].time_sig if part.measures else (4, 4))
                last_ts_sym = part.measures[m_start - 1].time_symbol if (0 < m_start <= len(part.measures)) else (part.measures[0].time_symbol if part.measures else None)
                for rel_i in range(n_target):
                    abs_i = m_start + rel_i
                    if 0 <= abs_i < len(part.measures):
                        md = part.measures[abs_i]
                        last_clef, last_key, last_ts, last_ts_sym = md.clef, md.key_fifths, md.time_sig, md.time_symbol
                        meas_slice.append(md)
                    else:
                        meas_slice.append(
                            MeasureData(
                                number=abs_i + 1,
                                clef=last_clef,
                                key_fifths=last_key,
                                time_sig=last_ts,
                                time_symbol=last_ts_sym,
                                events=[RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)],
                            )
                        )
                meas_slices.append(meas_slice)
            slice_end = m_start + n_target
        else:
            max_m_len = max((len(p.measures) for p in staff_parts), default=0)
            slice_start = 0
            slice_end = max_m_len
            for part in staff_parts:
                ms = list(part.measures)
                if len(ms) < max_m_len:
                    last_clef = ms[-1].clef if ms else "G-2"
                    last_key = ms[-1].key_fifths if ms else 0
                    last_ts = ms[-1].time_sig if ms else (4, 4)
                    last_ts_sym = ms[-1].time_symbol if ms else None
                    for pad_i in range(len(ms), max_m_len):
                        ms.append(
                            MeasureData(
                                number=pad_i + 1,
                                clef=last_clef,
                                key_fifths=last_key,
                                time_sig=last_ts,
                                time_symbol=last_ts_sym,
                                events=[RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)],
                            )
                        )
                meas_slices.append(ms)

        n_meas = len(meas_slices[0]) if meas_slices else 0
        max_voice_in_part = max(
            (
                int(getattr(ev, "voice", 1) or 1)
                for ms_s in meas_slices
                for md in ms_s
                for ev in md.events
            ),
            default=1,
        )
        voice_stride = max(4, max_voice_in_part)

        # Precompute per-staff direction and note-level spanner maps
        span_dirs_by_staff_rel_m: List[Dict[int, List[Tuple[int, int, str, Any, str]]]] = []
        tremolo_by_staff_ev: List[Dict[Tuple[int, int], List[Tuple[str, int]]]] = []
        gliss_by_staff_ev: List[Dict[Tuple[int, int], List[Tuple[str, str, int, str, str]]]] = []
        wavy_by_staff_ev: List[Dict[Tuple[int, int], List[Tuple[str, int, str]]]] = []

        for si, part in enumerate(staff_parts):
            ms_s = meas_slices[si]
            span_dirs_by_rel_m: Dict[int, List[Tuple[int, int, str, Any, str]]] = {}
            if ms_s:
                for hp_idx, hp in enumerate(part.hairpins):
                    if hp.end_measure < slice_start or hp.start_measure >= slice_end:
                        continue
                    wnum = (hp_idx % 6) + 1
                    if hp.start_measure < slice_start:
                        s_rel, s_beat = 0, 0.0
                    else:
                        s_rel, s_beat = hp.start_measure - slice_start, hp.start_beat
                    if hp.end_measure >= slice_end:
                        e_rel = len(ms_s) - 1
                        e_ts = ms_s[e_rel].time_sig
                        e_beat = e_ts[0] * (4.0 / max(1, e_ts[1]))
                    else:
                        e_rel, e_beat = hp.end_measure - slice_start, hp.end_beat
                    span_dirs_by_rel_m.setdefault(s_rel, []).append(
                        (int(round(s_beat * divisions)), 2, "wedge", (hp.kind, wnum), hp.placement)
                    )
                    span_dirs_by_rel_m.setdefault(e_rel, []).append(
                        (int(round(e_beat * divisions)), 0, "wedge", ("stop", wnum), hp.placement)
                    )

                for ot_idx, ot in enumerate(getattr(part, "ottavas", [])):
                    if ot.end_measure < slice_start or ot.start_measure >= slice_end:
                        continue
                    onum = (ot_idx % 6) + 1
                    if ot.start_measure < slice_start:
                        s_rel, s_beat = 0, 0.0
                    else:
                        s_rel, s_beat = ot.start_measure - slice_start, ot.start_beat
                    if ot.end_measure >= slice_end:
                        e_rel = len(ms_s) - 1
                        e_ts = ms_s[e_rel].time_sig
                        e_beat = e_ts[0] * (4.0 / max(1, e_ts[1]))
                    else:
                        e_rel, e_beat = ot.end_measure - slice_start, ot.end_beat
                    span_dirs_by_rel_m.setdefault(s_rel, []).append(
                        (int(round(s_beat * divisions)), 2, "octave-shift", (ot.kind, ot.size, onum), ot.placement)
                    )
                    span_dirs_by_rel_m.setdefault(e_rel, []).append(
                        (int(round(e_beat * divisions)), 0, "octave-shift", ("stop", ot.size, onum), ot.placement)
                    )

                clipped_peds: List[Tuple[int, float, int, float, str, bool, bool, str, Optional[str]]] = []
                for ped in getattr(part, "pedals", []):
                    if ped.end_measure < slice_start or ped.start_measure >= slice_end:
                        continue
                    if ped.start_measure < slice_start:
                        s_rel, s_beat = 0, 0.0
                    else:
                        s_rel, s_beat = ped.start_measure - slice_start, ped.start_beat
                    if ped.end_measure >= slice_end:
                        e_rel = len(ms_s) - 1
                        e_ts = ms_s[e_rel].time_sig
                        e_beat = e_ts[0] * (4.0 / max(1, e_ts[1]))
                    else:
                        e_rel, e_beat = ped.end_measure - slice_start, ped.end_beat
                    ped_pl = ped.placement if getattr(ped, "placement", None) in ("above", "below") else "below"
                    ped_txt = getattr(ped, "text", None)
                    clipped_peds.append((s_rel, float(s_beat), e_rel, float(e_beat), ped.kind, bool(ped.line), bool(ped.sign), ped_pl, ped_txt))

                for p_i, (s_rel, s_beat, e_rel, e_beat, pkind, pline, psign, ped_pl, ped_txt) in enumerate(clipped_peds):
                    prev_touches = (
                        p_i > 0
                        and clipped_peds[p_i - 1][4] == pkind
                        and clipped_peds[p_i - 1][2] == s_rel
                        and abs(clipped_peds[p_i - 1][3] - s_beat) < 1e-4
                    )
                    next_touches = (
                        p_i + 1 < len(clipped_peds)
                        and clipped_peds[p_i + 1][4] == pkind
                        and e_rel == clipped_peds[p_i + 1][0]
                        and abs(e_beat - clipped_peds[p_i + 1][1]) < 1e-4
                    )
                    if prev_touches:
                        span_dirs_by_rel_m.setdefault(s_rel, []).append(
                            (int(round(s_beat * divisions)), 2, "pedal", ("change", pline, psign, pkind, ped_txt), ped_pl)
                        )
                    else:
                        span_dirs_by_rel_m.setdefault(s_rel, []).append(
                            (int(round(s_beat * divisions)), 2, "pedal", ("start", pline, psign, pkind, ped_txt), ped_pl)
                        )
                    if not next_touches:
                        span_dirs_by_rel_m.setdefault(e_rel, []).append(
                            (int(round(e_beat * divisions)), 0, "pedal", ("stop", pline, psign, pkind, None), ped_pl)
                        )

            tremolo_by_ev: Dict[Tuple[int, int], List[Tuple[str, int]]] = {}
            gliss_by_ev: Dict[Tuple[int, int], List[Tuple[str, str, int, str, str]]] = {}
            wavy_by_ev: Dict[Tuple[int, int], List[Tuple[str, int, str]]] = {}
            if ms_s:
                for tr in getattr(part, "tremolo_spans", []):
                    if slice_start <= tr.start_measure < slice_end and slice_start <= tr.end_measure < slice_end:
                        nmk = max(1, min(4, int(getattr(tr, "marks", 3) or 3)))
                        tremolo_by_ev.setdefault((tr.start_measure, tr.start_event_idx), []).append(("start", nmk))
                        tremolo_by_ev.setdefault((tr.end_measure, tr.end_event_idx), []).append(("stop", nmk))
                for gl_idx, gl in enumerate(getattr(part, "glissandos", [])):
                    if slice_start <= gl.start_measure < slice_end and slice_start <= gl.end_measure < slice_end:
                        gnum = (gl_idx % 6) + 1
                        lt = str(getattr(gl, "line_type", "wavy") or "wavy").strip().lower()
                        tag_name = "slide" if lt == "solid" else "glissando"
                        gtxt = str(getattr(gl, "text", "") or "").strip()
                        gliss_by_ev.setdefault((gl.start_measure, gl.start_event_idx), []).append((tag_name, "start", gnum, lt, gtxt))
                        gliss_by_ev.setdefault((gl.end_measure, gl.end_event_idx), []).append((tag_name, "stop", gnum, lt, ""))
                for trl_idx, trl in enumerate(getattr(part, "trill_lines", [])):
                    if trl.end_measure < slice_start or trl.start_measure >= slice_end:
                        continue
                    wnum = (trl_idx % 6) + 1
                    s_abs = max(slice_start, trl.start_measure)
                    e_abs = min(slice_end - 1, trl.end_measure)
                    s_target_beat = 0.0 if trl.start_measure < slice_start else float(trl.start_beat)
                    start_key: Optional[Tuple[int, int]] = None
                    for am in range(s_abs, e_abs + 1):
                        md_w = ms_s[am - slice_start]
                        fallback_k: Optional[Tuple[int, int]] = None
                        for ei_w, ev_w in enumerate(md_w.events):
                            if isinstance(ev_w, NoteEvent) and not ev_w.is_grace:
                                if fallback_k is None:
                                    fallback_k = (am, ei_w)
                                if am > trl.start_measure or ev_w.beat_offset >= s_target_beat - 1e-3:
                                    start_key = (am, ei_w)
                                    break
                        if start_key is not None:
                            break
                        if fallback_k is not None:
                            start_key = fallback_k
                            break
                    stop_key: Optional[Tuple[int, int]] = None
                    for am in range(e_abs, s_abs - 1, -1):
                        md_w = ms_s[am - slice_start]
                        fallback_k = None
                        for ei_w in range(len(md_w.events) - 1, -1, -1):
                            ev_w = md_w.events[ei_w]
                            if isinstance(ev_w, NoteEvent) and not ev_w.is_grace:
                                if fallback_k is None:
                                    fallback_k = (am, ei_w)
                                if trl.end_measure >= slice_end or am < trl.end_measure or ev_w.beat_offset < float(trl.end_beat) - 1e-3:
                                    stop_key = (am, ei_w)
                                    break
                        if stop_key is not None:
                            break
                        if fallback_k is not None:
                            stop_key = fallback_k
                            break
                    if start_key is not None and stop_key is not None and start_key <= stop_key:
                        wl_pl = str(getattr(trl, "placement", "above") or "above")
                        wavy_by_ev.setdefault(start_key, []).append(("start", wnum, wl_pl))
                        wavy_by_ev.setdefault(stop_key, []).append(("stop", wnum, wl_pl))

            span_dirs_by_staff_rel_m.append(span_dirs_by_rel_m)
            tremolo_by_staff_ev.append(tremolo_by_ev)
            gliss_by_staff_ev.append(gliss_by_ev)
            wavy_by_staff_ev.append(wavy_by_ev)

        in_measure_repeat = [False] * n_staves
        in_slash_style = [False] * n_staves
        in_hyphen_word: Dict[Tuple[int, int, int], bool] = {}
        staff_tunings_list = [list(getattr(p, "staff_tunings", []) or ()) for p in staff_parts]

        for m_idx in range(n_meas):
            abs_m_idx = slice_start + m_idx
            meas0 = meas_slices[0][m_idx]
            m_num_out = (m_idx + 1) if measure_range is not None else meas0.number
            m_el = ET.SubElement(part_el, "measure", number=str(m_num_out))
            nominal_beats_m = meas0.time_sig[0] * (4.0 / max(1, meas0.time_sig[1]))
            max_fill_m = max(
                (
                    (ev.beat_offset + ev.beats)
                    for si in range(n_staves)
                    for ev in meas_slices[si][m_idx].events
                    if not (isinstance(ev, NoteEvent) and ev.is_grace)
                ),
                default=0.0,
            )
            has_mr_ev = all(
                any(isinstance(ev, RestEvent) and ev.is_measure_rest for ev in meas_slices[si][m_idx].events)
                for si in range(n_staves)
            )
            is_pickup_m = any(bool(getattr(meas_slices[si][m_idx], "implicit", False)) for si in range(n_staves)) or (
                abs_m_idx == 0
                and len(staff_parts[0].measures) > 1
                and any(bool(meas_slices[si][m_idx].events) for si in range(n_staves))
                and not has_mr_ev
                and max_fill_m < nominal_beats_m - 1e-3
            )
            if is_pickup_m:
                m_el.set("implicit", "yes")

            need_mrep_start = [meas_slices[si][m_idx].measure_repeat > 0 and not in_measure_repeat[si] for si in range(n_staves)]
            need_mrep_stop = [meas_slices[si][m_idx].measure_repeat == 0 and in_measure_repeat[si] for si in range(n_staves)]
            need_slash_start = [bool(getattr(meas_slices[si][m_idx], "slash_style", False)) and not in_slash_style[si] for si in range(n_staves)]
            need_slash_stop = [(not bool(getattr(meas_slices[si][m_idx], "slash_style", False))) and in_slash_style[si] for si in range(n_staves)]
            need_multirest = [int(getattr(meas_slices[si][m_idx], "multi_bar_rest", 0) or 0) > 1 for si in range(n_staves)]
            need_transpose = [getattr(meas_slices[si][m_idx], "transpose", None) is not None for si in range(n_staves)]
            need_staff_hidden = [bool(getattr(meas_slices[si][m_idx], "staff_hidden", False)) for si in range(n_staves)]

            any_attr_needed = (
                m_idx == 0
                or any(
                    meas_slices[si][m_idx].clef_change
                    or meas_slices[si][m_idx].key_change
                    or meas_slices[si][m_idx].time_change
                    or need_mrep_start[si]
                    or need_mrep_stop[si]
                    or need_slash_start[si]
                    or need_slash_stop[si]
                    or need_multirest[si]
                    or need_transpose[si]
                    or need_staff_hidden[si]
                    for si in range(n_staves)
                )
            )
            if any_attr_needed:
                attr = ET.SubElement(m_el, "attributes")
                if m_idx == 0:
                    ET.SubElement(attr, "divisions").text = str(divisions)
                # Key signature
                if n_staves == 1:
                    if m_idx == 0 or meas0.key_change:
                        k_el = ET.SubElement(attr, "key")
                        ET.SubElement(k_el, "fifths").text = str(meas0.key_fifths)
                else:
                    any_kc = any(meas_slices[si][m_idx].key_change for si in range(n_staves))
                    if m_idx == 0 or any_kc:
                        same_keys = all(meas_slices[si][m_idx].key_fifths == meas0.key_fifths for si in range(n_staves))
                        all_kc = all(meas_slices[si][m_idx].key_change for si in range(n_staves))
                        if same_keys and (m_idx == 0 or all_kc):
                            k_el = ET.SubElement(attr, "key")
                            ET.SubElement(k_el, "fifths").text = str(meas0.key_fifths)
                        else:
                            for si in range(n_staves):
                                meas_s = meas_slices[si][m_idx]
                                if m_idx == 0 or meas_s.key_change:
                                    k_el = ET.SubElement(attr, "key", number=str(si + 1))
                                    ET.SubElement(k_el, "fifths").text = str(meas_s.key_fifths)
                # Time signature
                if m_idx == 0 or any(meas_slices[si][m_idx].time_change for si in range(n_staves)):
                    t_sym = getattr(meas0, "time_symbol", None)
                    if t_sym is None and style is not None:
                        from .expressive_glyphs import resolve_time_sig_symbol
                        t_sym = resolve_time_sig_symbol(meas0.time_sig[0], meas0.time_sig[1], style, time_symbol=None)
                    t_el = ET.SubElement(attr, "time")
                    if t_sym in ("common", "cut"):
                        t_el.set("symbol", t_sym)
                    ET.SubElement(t_el, "beats").text = str(meas0.time_sig[0])
                    ET.SubElement(t_el, "beat-type").text = str(meas0.time_sig[1])
                if m_idx == 0 and n_staves >= 2:
                    ET.SubElement(attr, "staves").text = str(n_staves)
                # Clef(s)
                sl_vals: List[int] = []
                is_tab_clefs: List[bool] = []
                for si in range(n_staves):
                    meas_s = meas_slices[si][m_idx]
                    bar_clef = getattr(meas_s, "start_clef", None) or meas_s.clef
                    base_c = base_clef_code(bar_clef)
                    if m_idx == 0 or meas_s.clef_change:
                        _append_clef_el(attr, bar_clef, staff_num=(si + 1 if n_staves >= 2 else None))
                    sl_val = int(getattr(meas_s, "staff_lines", 5) or 5)
                    is_tab_clef = base_c.startswith("T-")
                    if is_tab_clef:
                        try:
                            tab_n = int(base_c.split("-", 1)[1])
                            if sl_val == 5 and tab_n >= 4 and tab_n != 5:
                                sl_val = tab_n
                        except ValueError:
                            pass
                    sl_vals.append(sl_val)
                    is_tab_clefs.append(is_tab_clef)
                # Staff details
                for si in range(n_staves):
                    emit_staff_details_m0 = m_idx == 0 and (sl_vals[si] != 5 or is_tab_clefs[si] or bool(staff_tunings_list[si]))
                    if emit_staff_details_m0 or need_staff_hidden[si]:
                        sd_el = ET.SubElement(attr, "staff-details")
                        if n_staves >= 2:
                            sd_el.set("number", str(si + 1))
                        if need_staff_hidden[si]:
                            sd_el.set("print-object", "no")
                        if emit_staff_details_m0:
                            ET.SubElement(sd_el, "staff-lines").text = str(max(1, min(8, sl_vals[si])))
                            for t_line, t_step, t_alt, t_oct in staff_tunings_list[si]:
                                st_el = ET.SubElement(sd_el, "staff-tuning", line=str(int(t_line)))
                                ET.SubElement(st_el, "tuning-step").text = str(t_step)
                                if int(t_alt) != 0:
                                    ET.SubElement(st_el, "tuning-alter").text = str(int(t_alt))
                                ET.SubElement(st_el, "tuning-octave").text = str(int(t_oct))
                # Transposition
                for si in range(n_staves):
                    meas_s = meas_slices[si][m_idx]
                    if need_transpose[si] and meas_s.transpose is not None:
                        tr_dia, tr_chr, tr_oct = meas_s.transpose
                        tr_el = ET.SubElement(attr, "transpose")
                        if n_staves >= 2:
                            tr_el.set("number", str(si + 1))
                        ET.SubElement(tr_el, "diatonic").text = str(int(tr_dia))
                        ET.SubElement(tr_el, "chromatic").text = str(int(tr_chr))
                        if int(tr_oct) != 0:
                            ET.SubElement(tr_el, "octave-change").text = str(int(tr_oct))
                # Measure styles (multi-rest, measure-repeat, slash)
                for si in range(n_staves):
                    meas_s = meas_slices[si][m_idx]
                    if need_multirest[si]:
                        ms_mr_el = ET.SubElement(attr, "measure-style")
                        if n_staves >= 2:
                            ms_mr_el.set("number", str(si + 1))
                        ET.SubElement(ms_mr_el, "multiple-rest").text = str(int(meas_s.multi_bar_rest))
                    if need_mrep_start[si]:
                        ms_el = ET.SubElement(attr, "measure-style")
                        if n_staves >= 2:
                            ms_el.set("number", str(si + 1))
                        mrep_el = ET.SubElement(ms_el, "measure-repeat", type="start")
                        mrep_el.text = str(int(meas_s.measure_repeat))
                        in_measure_repeat[si] = True
                    elif need_mrep_stop[si]:
                        ms_el = ET.SubElement(attr, "measure-style")
                        if n_staves >= 2:
                            ms_el.set("number", str(si + 1))
                        ET.SubElement(ms_el, "measure-repeat", type="stop")
                        in_measure_repeat[si] = False
                    if need_slash_start[si]:
                        ms_sl_el = ET.SubElement(attr, "measure-style")
                        if n_staves >= 2:
                            ms_sl_el.set("number", str(si + 1))
                        sl_tag = ET.SubElement(ms_sl_el, "slash", type="start")
                        if getattr(meas_s, "slash_use_stems", False):
                            sl_tag.set("use-stems", "yes")
                        in_slash_style[si] = True
                    elif need_slash_stop[si]:
                        ms_sl_el = ET.SubElement(attr, "measure-style")
                        if n_staves >= 2:
                            ms_sl_el.set("number", str(si + 1))
                        ET.SubElement(ms_sl_el, "slash", type="stop")
                        in_slash_style[si] = False

            # Left barline: forward repeat and/or volta ending start (shared across staves of <part>)
            volta_meas = next((meas_slices[si][m_idx] for si in range(n_staves) if meas_slices[si][m_idx].volta is not None), meas0)
            volta_start_here = False
            volta_end_here = False
            volta_num = "1"
            if volta_meas.volta is not None:
                v_start = max(slice_start, volta_meas.volta.start_measure)
                v_end = min(slice_end - 1, volta_meas.volta.end_measure)
                volta_start_here = abs_m_idx == v_start
                volta_end_here = abs_m_idx == v_end
                raw_v_num = (getattr(volta_meas.volta, "number", None) or "").strip()
                if raw_v_num and raw_v_num != "1":
                    volta_num = raw_v_num
                else:
                    v_digits = re.sub(r"[^0-9,]", "", volta_meas.volta.text or "").strip(",")
                    volta_num = v_digits or raw_v_num or "1"

            has_repeat_left = any(meas_slices[si][m_idx].left_barline == "repeat_left" for si in range(n_staves))
            if has_repeat_left or volta_start_here:
                bl_left = ET.SubElement(m_el, "barline", location="left")
                if has_repeat_left:
                    ET.SubElement(bl_left, "bar-style").text = "heavy-light"
                    ET.SubElement(bl_left, "repeat", direction="forward")
                if volta_start_here and volta_meas.volta is not None:
                    end_el = ET.SubElement(bl_left, "ending", number=volta_num, type="start")
                    end_el.text = volta_meas.volta.text

            prev_staff_end_div = 0
            for si in range(n_staves):
                s_num = si + 1
                staff_attr = s_num if n_staves >= 2 else None
                meas = meas_slices[si][m_idx]
                if si > 0 and prev_staff_end_div > 0:
                    bk_st = ET.SubElement(m_el, "backup")
                    ET.SubElement(bk_st, "duration").text = str(prev_staff_end_div)

                # Collect all beat-anchored directions for this (staff, measure)
                meas_dirs: List[Tuple[int, int, str, Any, str]] = list(span_dirs_by_staff_rel_m[si].get(m_idx, []))
                for dyn in meas.dynamics:
                    if dyn.text and dyn.text.strip():
                        meas_dirs.append(
                            (int(round(dyn.beat_offset * divisions)), 1, "dynamics", dyn.text.strip(), dyn.placement)
                        )
                for tmp in meas.tempos:
                    if tmp.text and tmp.text.strip():
                        tmp_pl = tmp.placement if getattr(tmp, "placement", None) in ("above", "below") else "above"
                        t_kind = getattr(tmp, "kind", "tempo") or "tempo"
                        t_fs = getattr(tmp, "font_style", None)
                        t_fw = getattr(tmp, "font_weight", None)
                        dir_kind = "other-direction" if t_kind == "other" else "words"
                        meas_dirs.append(
                            (int(round(tmp.beat_offset * divisions)), 3, dir_kind, (tmp.text.strip(), t_fs, t_fw), tmp_pl)
                        )
                for reh in getattr(meas, "rehearsals", []):
                    if reh.text and reh.text.strip():
                        reh_pl = reh.placement if getattr(reh, "placement", None) in ("above", "below") else "above"
                        meas_dirs.append(
                            (int(round(reh.beat_offset * divisions)), 0, "rehearsal", (reh.text.strip(), reh.enclosure), reh_pl)
                        )
                for nav in getattr(meas, "navigations", []):
                    n_kind = str(getattr(nav, "kind", "") or "").strip().lower()
                    if n_kind in ("segno", "coda"):
                        n_pl = nav.placement if getattr(nav, "placement", None) in ("above", "below") else "above"
                        meas_dirs.append(
                            (int(round(nav.beat_offset * divisions)), 0, n_kind, None, n_pl)
                        )
                for mc in getattr(meas, "mid_changes", []):
                    meas_dirs.append(
                        (int(round(mc.beat_offset * divisions)), -1, "mid-attributes", mc, "none")
                    )
                for harm in getattr(meas, "harmonies", []):
                    if (harm.text and harm.text.strip()) or getattr(harm, "frame", None) is not None:
                        h_pl = harm.placement if getattr(harm, "placement", None) in ("above", "below") else "above"
                        meas_dirs.append(
                            (int(round(harm.beat_offset * divisions)), 2, "harmony", harm, h_pl)
                        )
                for fb in getattr(meas, "figured_bass", []):
                    if fb.figures or fb.extend:
                        fb_pl = fb.placement if getattr(fb, "placement", None) in ("above", "below") else "below"
                        meas_dirs.append(
                            (int(round(fb.beat_offset * divisions)), 4, "figured-bass", fb, fb_pl)
                        )
                meas_dirs.sort(key=lambda item: (item[0], item[1]))
                dir_cursor = 0

                def _emit_dir_entry(entry: Tuple[int, int, str, Any, str]) -> None:
                    _, _, d_kind, d_payload, d_pl = entry
                    if d_kind == "harmony":
                        r_step = d_payload.root_step
                        r_alt = int(d_payload.root_alter or 0)
                        k_txt = d_payload.kind
                        k_attr_txt = d_payload.kind_text
                        b_step = d_payload.bass_step
                        b_alt = int(d_payload.bass_alter or 0)
                        degs_out = list(getattr(d_payload, "degrees", ()))
                        h_parens_out = bool(getattr(d_payload, "parentheses", False))

                        # Infer structured MusicXML fields when HarmonyEvent was constructed from text alone
                        if not r_step and d_payload.text and d_payload.text.strip().upper() not in ("N.C.", "NC", "NO CHORD"):
                            raw_t = d_payload.text.strip().replace("\u2212", "-")
                            if raw_t.startswith("(") and raw_t.endswith(")") and len(raw_t) > 2:
                                raw_inner = raw_t[1:-1].strip()
                                if re.match(r"^[A-Ga-g]", raw_inner):
                                    h_parens_out = True
                                    raw_t = raw_inner
                            m_h = re.match(r"^([A-Ga-g])([#b♯♭𝄪𝄫]?)(.*?)(?:/([A-Ga-g])([#b♯♭𝄪𝄫]?))?$", raw_t)
                            if m_h:
                                r_step = m_h.group(1).upper()
                                r_acc = m_h.group(2)
                                r_alt = 2 if r_acc == "𝄪" else (-2 if r_acc == "𝄫" else (1 if r_acc in ("#", "♯") else (-1 if r_acc in ("b", "♭") else 0)))
                                q_str = m_h.group(3) or ""
                                k_attr_txt = k_attr_txt or q_str
                                if m_h.group(4):
                                    b_step = m_h.group(4).upper()
                                    b_acc = m_h.group(5)
                                    b_alt = 2 if b_acc == "𝄪" else (-2 if b_acc == "𝄫" else (1 if b_acc in ("#", "♯") else (-1 if b_acc in ("b", "♭") else 0)))
                                q_low = q_str.lower()
                                if not k_txt or k_txt == "none":
                                    if q_str in ("", "maj", "M"):
                                        k_txt = "major"
                                    elif q_low in ("-", "m", "min", "mi"):
                                        k_txt = "minor"
                                    elif q_low in ("-7b5", "m7b5", "min7b5", "m7(b5)", "m7-5", "-7(b5)", "-7-5", "ø7", "ø", "∅7", "∅", "⌀7", "⌀"):
                                        k_txt = "half-diminished"
                                    elif q_low in ("-7", "m7", "min7", "mi7"):
                                        k_txt = "minor-seventh"
                                    elif q_low in ("-6", "m6", "min6", "mi6"):
                                        k_txt = "minor-sixth"
                                    elif q_low.startswith(("-9", "m9", "min9", "mi9")):
                                        k_txt = "minor-ninth"
                                    elif q_low.startswith(("-11", "m11", "min11", "mi11")):
                                        k_txt = "minor-11th"
                                    elif q_low.startswith(("-13", "m13", "min13", "mi13")):
                                        k_txt = "minor-13th"
                                    elif q_low in ("maj7", "m7+", "7m", "ma7", "Δ7", "∆7", "△7", "▲7", "Δ", "∆", "△", "▲") or q_str == "M7":
                                        k_txt = "major-seventh"
                                    elif q_low.startswith(("maj9", "ma9", "Δ9", "∆9", "△9", "▲9")) or q_str.startswith("M9"):
                                        k_txt = "major-ninth"
                                    elif q_low.startswith(("maj11", "ma11", "Δ11", "∆11", "△11", "▲11")) or q_str.startswith("M11"):
                                        k_txt = "major-11th"
                                    elif q_low.startswith(("maj13", "ma13", "Δ13", "∆13", "△13", "▲13")) or q_str.startswith("M13"):
                                        k_txt = "major-13th"
                                    elif q_low in ("6", "6/9", "69"):
                                        k_txt = "major-sixth"
                                        if q_low in ("6/9", "69") and not degs_out:
                                            degs_out.append(("9", 0, "add"))
                                    elif q_low.startswith(("dim7", "°7", "º7", "o7")):
                                        k_txt = "diminished-seventh"
                                    elif q_low.startswith(("dim", "°", "º", "o")):
                                        k_txt = "diminished"
                                    elif q_low.startswith(("aug", "+")):
                                        k_txt = "augmented"
                                    elif "sus4" in q_low or q_low == "sus" or q_low.endswith("sus"):
                                        k_txt = "suspended-fourth"
                                    elif "sus2" in q_low:
                                        k_txt = "suspended-second"
                                    elif q_low.startswith(("7", "9", "11", "13", "alt")):
                                        if q_low.startswith("9"):
                                            k_txt = "dominant-ninth"
                                        elif q_low.startswith("11"):
                                            k_txt = "dominant-11th"
                                        elif q_low.startswith("13"):
                                            k_txt = "dominant-13th"
                                        else:
                                            k_txt = "dominant"
                                        if not degs_out:
                                            for m_alt in re.finditer(r"([#b♯♭+-])(5|9|11|13)", q_low):
                                                da_val = 1 if m_alt.group(1) in ("#", "♯", "+") else -1
                                                degs_out.append((m_alt.group(2), da_val, "alter"))
                                    elif q_low in ("ped", "pedal"):
                                        k_txt = "pedal"
                                    else:
                                        k_txt = "other"

                        h_el = ET.SubElement(m_el, "harmony", placement=d_pl)
                        if h_parens_out:
                            h_el.set("parentheses", "yes")
                        if r_step:
                            r_sub = ET.SubElement(h_el, "root")
                            ET.SubElement(r_sub, "root-step").text = r_step
                            if r_alt:
                                ET.SubElement(r_sub, "root-alter").text = str(r_alt)
                        k_sub = ET.SubElement(h_el, "kind")
                        k_sub.text = k_txt or ("none" if not r_step else "major")
                        if getattr(d_payload, "kind_use_symbols", False):
                            k_sub.set("use-symbols", "yes")
                        if k_attr_txt:
                            k_sub.set("text", k_attr_txt)
                        elif not r_step and d_payload.text:
                            k_sub.set("text", d_payload.text)
                        if b_step:
                            b_sub = ET.SubElement(h_el, "bass")
                            ET.SubElement(b_sub, "bass-step").text = b_step
                            if b_alt:
                                ET.SubElement(b_sub, "bass-alter").text = str(b_alt)
                        for d_val, d_alt, d_type in degs_out:
                            d_val_s = str(d_val).strip()
                            if not d_val_s:
                                continue
                            deg_sub = ET.SubElement(h_el, "degree")
                            ET.SubElement(deg_sub, "degree-value").text = d_val_s
                            ET.SubElement(deg_sub, "degree-alter").text = str(int(d_alt))
                            ET.SubElement(deg_sub, "degree-type").text = str(d_type or "add").strip().lower()
                        h_frame = getattr(d_payload, "frame", None)
                        if h_frame is not None:
                            fr_sub = ET.SubElement(h_el, "frame")
                            ET.SubElement(fr_sub, "frame-strings").text = str(int(h_frame.strings))
                            ET.SubElement(fr_sub, "frame-frets").text = str(int(h_frame.frets))
                            if int(h_frame.first_fret) > 1:
                                ET.SubElement(fr_sub, "first-fret").text = str(int(h_frame.first_fret))
                            for fn_str, fn_fret, fn_barre in getattr(h_frame, "notes", ()):
                                fn_sub = ET.SubElement(fr_sub, "frame-note")
                                ET.SubElement(fn_sub, "string").text = str(int(fn_str))
                                ET.SubElement(fn_sub, "fret").text = str(int(fn_fret))
                                if fn_barre in ("start", "stop"):
                                    ET.SubElement(fn_sub, "barre", type=str(fn_barre))
                        if staff_attr is not None:
                            ET.SubElement(h_el, "staff").text = str(staff_attr)
                    elif d_kind == "figured-bass":
                        fb_el = ET.SubElement(m_el, "figured-bass", placement=d_pl)
                        if getattr(d_payload, "parentheses", False):
                            fb_el.set("parentheses", "yes")
                        if not d_payload.figures and d_payload.extend:
                            fig_sub = ET.SubElement(fb_el, "figure")
                            ET.SubElement(fig_sub, "extend")
                        for row_s in d_payload.figures:
                            fig_sub = ET.SubElement(fb_el, "figure")
                            s_rem = row_s
                            for tok, xml_acc in (
                                ("bb", "flat-flat"),
                                ("x", "double-sharp"),
                                ("#", "sharp"),
                                ("b", "flat"),
                                ("n", "natural"),
                                ("+", "vertical"),
                                ("\\", "back-slash"),
                                ("/", "slash"),
                            ):
                                if s_rem.startswith(tok):
                                    ET.SubElement(fig_sub, "prefix").text = xml_acc
                                    s_rem = s_rem[len(tok):]
                                    break
                            suffix_xml: Optional[str] = None
                            for tok, xml_acc in (
                                ("bb", "flat-flat"),
                                ("x", "double-sharp"),
                                ("\\", "back-slash"),
                                ("/", "slash"),
                                ("+", "vertical"),
                                ("#", "sharp"),
                                ("b", "flat"),
                                ("n", "natural"),
                            ):
                                if s_rem.endswith(tok):
                                    suffix_xml = xml_acc
                                    s_rem = s_rem[:-len(tok)]
                                    break
                            if s_rem:
                                ET.SubElement(fig_sub, "figure-number").text = s_rem
                            if suffix_xml:
                                ET.SubElement(fig_sub, "suffix").text = suffix_xml
                            if d_payload.extend:
                                ET.SubElement(fig_sub, "extend")
                        if staff_attr is not None:
                            ET.SubElement(fb_el, "staff").text = str(staff_attr)
                    elif d_kind == "mid-attributes":
                        mc_attr = ET.SubElement(m_el, "attributes")
                        if d_payload.kind == "clef":
                            _append_clef_el(mc_attr, str(d_payload.value), staff_num=staff_attr)
                        elif d_payload.kind == "key":
                            k_mid = ET.SubElement(mc_attr, "key")
                            if staff_attr is not None:
                                k_mid.set("number", str(staff_attr))
                            ET.SubElement(k_mid, "fifths").text = str(int(d_payload.value))
                        elif d_payload.kind == "time" and isinstance(d_payload.value, tuple):
                            t_mid = ET.SubElement(mc_attr, "time")
                            if len(d_payload.value) >= 3 and d_payload.value[2] in ("common", "cut"):
                                t_mid.set("symbol", str(d_payload.value[2]))
                            ET.SubElement(t_mid, "beats").text = str(int(d_payload.value[0]))
                            ET.SubElement(t_mid, "beat-type").text = str(int(d_payload.value[1]))
                    else:
                        _emit_direction_el(m_el, d_kind, d_payload, d_pl, staff_num=staff_attr)

                def _flush_dirs_up_to(limit_div: int, cur_pos_div: int = 0) -> None:
                    nonlocal dir_cursor
                    if dir_cursor >= len(meas_dirs) or meas_dirs[dir_cursor][0] > limit_div:
                        return
                    pos_div = cur_pos_div
                    while dir_cursor < len(meas_dirs) and meas_dirs[dir_cursor][0] <= limit_div:
                        target_div = max(0, meas_dirs[dir_cursor][0])
                        if target_div < pos_div:
                            bk_d = ET.SubElement(m_el, "backup")
                            ET.SubElement(bk_d, "duration").text = str(pos_div - target_div)
                            pos_div = target_div
                        elif target_div > pos_div:
                            fw_d = ET.SubElement(m_el, "forward")
                            ET.SubElement(fw_d, "duration").text = str(target_div - pos_div)
                            pos_div = target_div
                        while dir_cursor < len(meas_dirs) and max(0, meas_dirs[dir_cursor][0]) == target_div:
                            _emit_dir_entry(meas_dirs[dir_cursor])
                            dir_cursor += 1
                    if pos_div < cur_pos_div:
                        fw_rest = ET.SubElement(m_el, "forward")
                        ET.SubElement(fw_rest, "duration").text = str(cur_pos_div - pos_div)
                    elif pos_div > cur_pos_div:
                        bk_rest = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_rest, "duration").text = str(pos_div - cur_pos_div)

                def _flush_remaining_dirs_exact(cur_pos_div: int) -> None:
                    if dir_cursor < len(meas_dirs):
                        _flush_dirs_up_to(meas_dirs[-1][0], cur_pos_div)

                # Empty measures must still carry a full-measure rest so downstream converters
                # preserve every barline 1:1 with the rendered system.
                full_meas_div = max(1, int(round(meas.time_sig[0] * (4.0 / max(1, meas.time_sig[1])) * divisions)))
                if not meas.events:
                    _flush_dirs_up_to(0)
                    n_el = ET.SubElement(m_el, "note")
                    r_el = ET.SubElement(n_el, "rest")
                    r_el.set("measure", "yes")
                    ET.SubElement(n_el, "duration").text = str(full_meas_div)
                    ET.SubElement(n_el, "voice").text = str(1 + si * voice_stride)
                    if staff_attr is not None:
                        ET.SubElement(n_el, "staff").text = str(staff_attr)
                    _flush_remaining_dirs_exact(full_meas_div)
                    prev_staff_end_div = full_meas_div
                else:
                    # Group events by voice and track exact divisions cursor for clean <backup>/<forward>
                    voices = sorted({getattr(e, "voice", 1) for e in meas.events}) or [1]
                    prev_cursor_div = 0
                    for v_pos, v in enumerate(voices):
                        v_out = v + si * voice_stride
                        v_evs = [
                            (ev_idx, e)
                            for ev_idx, e in enumerate(meas.events)
                            if getattr(e, "voice", 1) == v
                        ]
                        beam_grp_indices: Dict[int, List[int]] = {}
                        for ev_idx, e in v_evs:
                            if isinstance(e, NoteEvent) and not e.is_grace and e.beam_group is not None:
                                beam_grp_indices.setdefault(e.beam_group, []).append(ev_idx)
                        beam_state_by_ev: Dict[int, str] = {}
                        for _bg_id, _idxs in beam_grp_indices.items():
                            if len(_idxs) >= 2:
                                for pos_b, ei_b in enumerate(_idxs):
                                    if pos_b == 0:
                                        beam_state_by_ev[ei_b] = "begin"
                                    elif pos_b == len(_idxs) - 1:
                                        beam_state_by_ev[ei_b] = "end"
                                    else:
                                        beam_state_by_ev[ei_b] = "continue"
                        if v_pos > 0 and prev_cursor_div > 0:
                            bk = ET.SubElement(m_el, "backup")
                            ET.SubElement(bk, "duration").text = str(prev_cursor_div)
                        cursor_div = 0

                        def _sync_cursor_to(target_div: int) -> None:
                            nonlocal cursor_div
                            t_div = max(0, int(target_div))
                            if t_div > cursor_div:
                                if v_pos == 0 and t_div > 0:
                                    _flush_dirs_up_to(t_div - 1, cursor_div)
                                fw = ET.SubElement(m_el, "forward")
                                ET.SubElement(fw, "duration").text = str(t_div - cursor_div)
                                cursor_div = t_div
                            elif t_div < cursor_div:
                                bk = ET.SubElement(m_el, "backup")
                                ET.SubElement(bk, "duration").text = str(cursor_div - t_div)
                                cursor_div = t_div
                            if v_pos == 0:
                                _flush_dirs_up_to(cursor_div, cursor_div)

                        for ev_idx, ev in v_evs:
                            if isinstance(ev, RestEvent):
                                _sync_cursor_to(int(round(ev.beat_offset * divisions)))
                                n_el = ET.SubElement(m_el, "note")
                                if getattr(ev, "hidden", False):
                                    n_el.set("print-object", "no")
                                if getattr(ev, "is_cue", False):
                                    ET.SubElement(n_el, "cue")
                                r_el = ET.SubElement(n_el, "rest")
                                if ev.is_measure_rest:
                                    r_el.set("measure", "yes")
                                dur_div = max(
                                    1,
                                    int(
                                        round(
                                            (
                                                meas.time_sig[0] * (4.0 / max(1, meas.time_sig[1]))
                                                if ev.is_measure_rest
                                                else ev.beats
                                            )
                                            * divisions
                                        )
                                    ),
                                )
                                ET.SubElement(n_el, "duration").text = str(dur_div)
                                ET.SubElement(n_el, "voice").text = str(v_out)
                                if not ev.is_measure_rest:
                                    ET.SubElement(n_el, "type").text = ev.duration_kind
                                    for _ in range(ev.dots):
                                        ET.SubElement(n_el, "dot")
                                    if ev.tuplet_actual and ev.tuplet_normal:
                                        tm = ET.SubElement(n_el, "time-modification")
                                        ET.SubElement(tm, "actual-notes").text = str(ev.tuplet_actual)
                                        ET.SubElement(tm, "normal-notes").text = str(ev.tuplet_normal)
                                if staff_attr is not None:
                                    ET.SubElement(n_el, "staff").text = str(staff_attr)
                                _append_notations_el(
                                    n_el,
                                    tuplet_pos=ev.tuplet_pos if (ev.tuplet_actual and ev.tuplet_normal) else None,
                                    articulations=ev.articulations,
                                )
                                cursor_div += dur_div
                            elif isinstance(ev, NoteEvent):
                                _sync_cursor_to(int(round(ev.beat_offset * divisions)))
                                dur_div = max(1, int(round(ev.beats * divisions))) if not ev.is_grace else 0
                                for h_i, step in enumerate(ev.staff_steps):
                                    n_el = ET.SubElement(m_el, "note")
                                    if getattr(ev, "is_cue", False):
                                        ET.SubElement(n_el, "cue")
                                    if ev.is_grace:
                                        g_el = ET.SubElement(n_el, "grace")
                                        if ev.grace_slash:
                                            g_el.set("slash", "yes")
                                    if h_i > 0:
                                        ET.SubElement(n_el, "chord")
                                    if h_i < len(ev.pitches_info):
                                        letter, octave, alter = ev.pitches_info[h_i]
                                    else:
                                        letter, octave = _staff_step_to_letter_octave(step, meas.clef)
                                        alter = 0
                                    if getattr(ev, "unpitched", False):
                                        up_el = ET.SubElement(n_el, "unpitched")
                                        ET.SubElement(up_el, "display-step").text = letter
                                        ET.SubElement(up_el, "display-octave").text = str(octave)
                                    else:
                                        pitch_el = ET.SubElement(n_el, "pitch")
                                        ET.SubElement(pitch_el, "step").text = letter
                                        if alter != 0:
                                            ET.SubElement(pitch_el, "alter").text = str(alter)
                                        ET.SubElement(pitch_el, "octave").text = str(octave)
                                    if not ev.is_grace:
                                        ET.SubElement(n_el, "duration").text = str(dur_div)
                                    has_tie_stop = h_i < len(ev.tie_stops) and bool(ev.tie_stops[h_i])
                                    has_tie_start = h_i < len(ev.tie_starts) and bool(ev.tie_starts[h_i])
                                    if has_tie_stop:
                                        ET.SubElement(n_el, "tie", type="stop")
                                    if has_tie_start:
                                        ET.SubElement(n_el, "tie", type="start")
                                    ET.SubElement(n_el, "voice").text = str(v_out)
                                    ET.SubElement(n_el, "type").text = ev.duration_kind
                                    for _ in range(ev.dots):
                                        ET.SubElement(n_el, "dot")
                                    nh_shape = ev.noteheads[h_i] if h_i < len(getattr(ev, "noteheads", ())) else None
                                    if nh_shape and nh_shape != "normal":
                                        ET.SubElement(n_el, "notehead").text = str(nh_shape)
                                    acc = ev.accidentals[h_i] if h_i < len(ev.accidentals) else None
                                    if acc and acc in acc_to_mxml:
                                        acc_el = ET.SubElement(n_el, "accidental")
                                        acc_el.text = acc_to_mxml[acc]
                                        if h_i < len(ev.courtesy_accidentals) and ev.courtesy_accidentals[h_i]:
                                            acc_el.set("parentheses", "yes")
                                            acc_el.set("cautionary", "yes")
                                    if ev.tuplet_actual and ev.tuplet_normal and not ev.is_grace:
                                        tm = ET.SubElement(n_el, "time-modification")
                                        ET.SubElement(tm, "actual-notes").text = str(ev.tuplet_actual)
                                        ET.SubElement(tm, "normal-notes").text = str(ev.tuplet_normal)
                                    if h_i == 0 and ev.stem_dir in (1, -1, 0):
                                        stem_str = "up" if ev.stem_dir == 1 else ("down" if ev.stem_dir == -1 else "none")
                                        ET.SubElement(n_el, "stem").text = stem_str
                                    if staff_attr is not None:
                                        ET.SubElement(n_el, "staff").text = str(staff_attr)
                                    if h_i == 0 and ev_idx in beam_state_by_ev:
                                        ET.SubElement(n_el, "beam", number="1").text = beam_state_by_ev[ev_idx]
                                    ev_key = (abs_m_idx, ev_idx)
                                    _append_notations_el(
                                        n_el,
                                        tie_stop=has_tie_stop,
                                        tie_start=has_tie_start,
                                        slur_stops=ev.slur_stops if h_i == 0 else None,
                                        slur_starts=ev.slur_starts if h_i == 0 else None,
                                        tuplet_pos=(
                                            ev.tuplet_pos
                                            if (h_i == 0 and ev.tuplet_actual and ev.tuplet_normal and not ev.is_grace)
                                            else None
                                        ),
                                        articulations=ev.articulations if h_i == 0 else None,
                                        string_num=ev.strings[h_i] if h_i < len(getattr(ev, "strings", ())) else None,
                                        fret_num=ev.frets[h_i] if h_i < len(getattr(ev, "frets", ())) else None,
                                        hopo_starts=getattr(ev, "hopo_starts", None) if h_i == 0 else None,
                                        hopo_stops=getattr(ev, "hopo_stops", None) if h_i == 0 else None,
                                        bend=ev.bends[h_i] if h_i < len(getattr(ev, "bends", ())) else None,
                                        sticking=getattr(ev, "sticking", None) if h_i == 0 else None,
                                        fingerings=getattr(ev, "fingerings", None) if h_i == 0 else None,
                                        wavy_lines=wavy_by_staff_ev[si].get(ev_key) if h_i == 0 else None,
                                        tremolo_2n=tremolo_by_staff_ev[si].get(ev_key) if h_i == 0 else None,
                                        glissandos=gliss_by_staff_ev[si].get(ev_key) if h_i == 0 else None,
                                    )
                                    ev_exts = getattr(ev, "lyric_extends", None) or ()
                                    if h_i == 0 and (ev.lyrics or ev_exts):
                                        ext_by_v = {int(ev_v): str(ev_t) for ev_v, ev_t in ev_exts}
                                        lyr_by_v = {int(lv): str(lt) for lv, lt in ev.lyrics}
                                        verse_order: List[int] = []
                                        for lv, _ in ev.lyrics:
                                            if int(lv) not in verse_order:
                                                verse_order.append(int(lv))
                                        for ev_v, _ in ev_exts:
                                            if int(ev_v) not in verse_order:
                                                verse_order.append(int(ev_v))
                                        ev_sylls = getattr(ev, "lyric_syllabics", None) or {}
                                        for vno in verse_order:
                                            lyr_el = ET.SubElement(n_el, "lyric", number=str(vno))
                                            if vno in lyr_by_v:
                                                l_txt = lyr_by_v[vno]
                                                h_key = (si, v, vno)
                                                was_hyph = in_hyphen_word.get(h_key, False)
                                                explicit_syll = ev_sylls.get(vno)
                                                if l_txt.endswith("-") and len(l_txt) > 1:
                                                    syll_out = (
                                                        explicit_syll
                                                        if explicit_syll in ("begin", "middle")
                                                        else ("middle" if was_hyph else "begin")
                                                    )
                                                    text_body = l_txt[:-1]
                                                    in_hyphen_word[h_key] = True
                                                else:
                                                    syll_out = (
                                                        explicit_syll
                                                        if explicit_syll in ("single", "end")
                                                        else ("end" if was_hyph else "single")
                                                    )
                                                    text_body = l_txt
                                                    in_hyphen_word[h_key] = False
                                                if "‿" in text_body:
                                                    parts_el = [p for p in text_body.split("‿") if p]
                                                    if parts_el:
                                                        for pi, part_s in enumerate(parts_el):
                                                            if pi == 0:
                                                                ET.SubElement(lyr_el, "syllabic").text = (
                                                                    "end" if was_hyph else ("single" if len(parts_el) > 1 else syll_out)
                                                                )
                                                            else:
                                                                ET.SubElement(lyr_el, "elision").text = "‿"
                                                                ET.SubElement(lyr_el, "syllabic").text = (
                                                                    syll_out if pi == len(parts_el) - 1 else "single"
                                                                )
                                                            ET.SubElement(lyr_el, "text").text = part_s
                                                    else:
                                                        ET.SubElement(lyr_el, "syllabic").text = syll_out
                                                        ET.SubElement(lyr_el, "text").text = text_body
                                                else:
                                                    ET.SubElement(lyr_el, "syllabic").text = syll_out
                                                    ET.SubElement(lyr_el, "text").text = text_body
                                            if vno in ext_by_v:
                                                ET.SubElement(lyr_el, "extend", type=ext_by_v[vno])
                                if not ev.is_grace:
                                    cursor_div += dur_div
                        if v_pos == 0:
                            _flush_remaining_dirs_exact(cursor_div)
                        prev_cursor_div = cursor_div
                    prev_staff_end_div = prev_cursor_div

            # Right barline: repeat backward, double/final bar-style, and/or volta ending stop
            right_bl = next(
                (meas_slices[si][m_idx].barline for si in range(n_staves) if meas_slices[si][m_idx].barline != "single"),
                meas0.barline,
            )
            if right_bl == "repeat_right" or right_bl in bar_style_map or volta_end_here:
                bl_el = ET.SubElement(m_el, "barline", location="right")
                if right_bl == "repeat_right":
                    ET.SubElement(bl_el, "bar-style").text = "light-heavy"
                    ET.SubElement(bl_el, "repeat", direction="backward")
                elif right_bl in bar_style_map:
                    ET.SubElement(bl_el, "bar-style").text = bar_style_map[right_bl]
                if volta_end_here and volta_meas.volta is not None:
                    e_type = (
                        "stop"
                        if (volta_meas.volta.closed_right and abs_m_idx == volta_meas.volta.end_measure)
                        else "discontinue"
                    )
                    ET.SubElement(bl_el, "ending", number=volta_num, type=e_type)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


# ---------------------------------------------------------------------------
# Opt-in v47 Handwritten '%' Measure-Repeat Injection (beKern-Synchronized)
# ---------------------------------------------------------------------------


def _measure_repeat_content_signature(meas: MeasureData) -> Optional[Tuple[Any, ...]]:
    """Return a canonical content signature if ``meas`` is eligible for 1-bar ``mrep-1`` repeat, else ``None``."""
    if int(getattr(meas, "measure_repeat", 0) or 0) != 0:
        return None
    if int(getattr(meas, "multi_bar_rest", 0) or 0) > 1:
        return None
    if bool(getattr(meas, "staff_hidden", False)) or bool(getattr(meas, "slash_style", False)):
        return None
    if meas.clef_change or meas.key_change or meas.time_change:
        return None
    if meas.volta is not None or getattr(meas, "mid_changes", None) or getattr(meas, "inst_change", None):
        return None
    if getattr(meas, "tempos", None) or getattr(meas, "rehearsals", None) or getattr(meas, "navigations", None):
        return None

    has_note = False
    ev_sigs: List[Tuple[Any, ...]] = []
    open_ties = 0
    open_slur_ids: List[int] = []
    for ev in meas.events:
        if isinstance(ev, NoteEvent):
            has_note = True
            t_stops = tuple(bool(x) for x in (getattr(ev, "tie_stops", ()) or ()))
            t_starts = tuple(bool(x) for x in (getattr(ev, "tie_starts", ()) or ()))
            n_tie_stops = sum(1 for x in t_stops if x)
            n_tie_starts = sum(1 for x in t_starts if x)
            if n_tie_stops > open_ties:
                return None
            open_ties = open_ties - n_tie_stops + n_tie_starts
            s_stops = tuple(int(x) for x in (getattr(ev, "slur_stops", ()) or ()))
            s_starts = tuple(int(x) for x in (getattr(ev, "slur_starts", ()) or ()))
            for sid in s_stops:
                if sid not in open_slur_ids:
                    return None
                open_slur_ids.remove(sid)
            for sid in s_starts:
                open_slur_ids.append(sid)
            bends_sig = tuple(
                tuple(b) if isinstance(b, list) else b
                for b in (getattr(ev, "bends", ()) or ())
            )
            ev_sigs.append(
                (
                    "note",
                    int(getattr(ev, "voice", 1) or 1),
                    round(float(ev.beat_offset), 4),
                    round(float(ev.beats), 4),
                    str(ev.duration_kind),
                    int(ev.dots),
                    tuple(int(s) for s in ev.staff_steps),
                    tuple(ev.accidentals),
                    tuple(ev.pitches_info),
                    bool(ev.is_grace),
                    bool(getattr(ev, "grace_slash", False)),
                    ev.tuplet_actual,
                    ev.tuplet_normal,
                    tuple(ev.articulations),
                    bool(getattr(ev, "unpitched", False)),
                    bool(getattr(ev, "is_cue", False)),
                    tuple(getattr(ev, "noteheads", ()) or ()),
                    tuple(bool(x) for x in (getattr(ev, "courtesy_accidentals", ()) or ())),
                    tuple(getattr(ev, "strings", ()) or ()),
                    tuple(getattr(ev, "frets", ()) or ()),
                    bends_sig,
                    tuple(str(x) for x in (getattr(ev, "fingerings", ()) or ())),
                    getattr(ev, "sticking", None),
                    t_starts,
                    t_stops,
                    len(s_starts),
                    len(s_stops),
                    tuple(ev.lyrics),
                )
            )
        elif isinstance(ev, RestEvent):
            if ev.is_measure_rest:
                return None
            ev_sigs.append(
                (
                    "rest",
                    int(getattr(ev, "voice", 1) or 1),
                    round(float(ev.beat_offset), 4),
                    round(float(ev.beats), 4),
                    str(ev.duration_kind),
                    int(ev.dots),
                    ev.tuplet_actual,
                    ev.tuplet_normal,
                    tuple(ev.articulations),
                    bool(getattr(ev, "hidden", False)),
                )
            )
    if not has_note or open_ties != 0 or open_slur_ids:
        return None

    dyn_sigs = tuple(
        (round(float(d.beat_offset), 4), str(d.text), str(d.placement))
        for d in getattr(meas, "dynamics", ()) or ()
    )
    harm_sigs = tuple(
        (round(float(h.beat_offset), 4), str(h.text), str(h.placement))
        for h in getattr(meas, "harmonies", ()) or ()
    )
    fb_sigs = tuple(
        (round(float(fb.beat_offset), 4), tuple(fb.figures), bool(fb.extend))
        for fb in getattr(meas, "figured_bass", ()) or ()
    )
    return (
        str(meas.clef),
        int(meas.key_fifths),
        tuple(meas.time_sig),
        tuple(ev_sigs),
        dyn_sigs,
        harm_sigs,
        fb_sigs,
    )


def apply_v47_mrep_positions(
    score: ParsedScore,
    positions: Sequence[Tuple[int, int]],
    *,
    inplace: bool = False,
) -> ParsedScore:
    """Apply explicit ``(part_index, measure_index)`` 1-bar ``mrep-1`` markers onto ``score``."""
    out = score if inplace else copy.deepcopy(score)
    for p_i, m_i in positions:
        if 0 <= int(p_i) < len(out.parts):
            part = out.parts[int(p_i)]
            if 0 <= int(m_i) < len(part.measures):
                md = part.measures[int(m_i)]
                md.measure_repeat = 1
                md.events = [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]
    return out


def inject_v47_measure_repeats(
    score: ParsedScore,
    v47_mrep_inject_prob: float = 0.0,
    *,
    seed: int = 42,
    rng: Optional[Any] = None,
    system_starts: Optional[Sequence[int]] = None,
    inplace: bool = False,
) -> ParsedScore:
    """Convert consecutive identical measures into ``mrep-1`` (``%``) repeats with probability ``v47_mrep_inject_prob``.

    Legacy default ``0.0`` returns ``score`` untouched. When ``> 0.0``, eligible
    consecutive identical measures (excluding ``system_starts``) receive
    ``measure_repeat = 1`` and synchronized full-measure-rest events so
    ``export_score_to_musicxml`` / ``beKern`` emit ``mrep-1`` while ``renderer``
    draws handwritten ``%`` / ``//`` ``MEASURE_REPEAT_ARCHETYPES``.
    """
    prob = max(0.0, min(1.0, float(v47_mrep_inject_prob or 0.0)))
    if prob <= 0.0:
        return score

    if rng is None:
        import numpy as np

        eff_rng = np.random.default_rng((int(seed) ^ 0x4D524550) & 0x7FFFFFFF)
    else:
        eff_rng = rng

    sys_start_set = {int(m) for m in system_starts} if system_starts is not None else set()
    out = score if inplace else copy.deepcopy(score)

    for part in out.parts:
        spanner_measures: set[int] = set()
        for span_attr in ("hairpins", "ottavas", "pedals", "tremolo_spans", "trill_lines", "glissandos"):
            for spn in getattr(part, span_attr, ()) or ():
                s_m = int(getattr(spn, "start_measure", 0))
                e_m = int(getattr(spn, "end_measure", -1))
                for k in range(max(0, s_m), min(len(part.measures), e_m + 1)):
                    spanner_measures.add(k)
        for span_attr in ("ties", "slurs"):
            for spn in getattr(part, span_attr, ()) or ():
                s_m = int(getattr(spn, "start_measure", 0))
                e_m = int(getattr(spn, "end_measure", -1))
                if s_m != e_m:
                    for k in range(max(0, s_m), min(len(part.measures), e_m + 1)):
                        spanner_measures.add(k)

        orig_sigs = [_measure_repeat_content_signature(m) for m in part.measures]
        for m_i in range(1, len(part.measures)):
            if m_i in spanner_measures or (m_i - 1) in spanner_measures:
                continue
            prev_m = part.measures[m_i - 1]
            cur_m = part.measures[m_i]
            if prev_m.barline not in ("single", "none", ""):
                continue
            if cur_m.left_barline not in ("none", "single", ""):
                continue
            sig_prev = orig_sigs[m_i - 1]
            sig_cur = orig_sigs[m_i]
            if sig_prev is None or sig_cur != sig_prev:
                continue
            roll = float(eff_rng.random())
            if m_i in sys_start_set:
                continue
            if roll < prob:
                cur_m.measure_repeat = 1
                cur_m.events = [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]

    return out
