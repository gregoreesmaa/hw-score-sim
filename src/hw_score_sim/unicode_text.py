"""Script-aware non-Latin Unicode handwriting renderer (Cyrillic, Greek, CJK, RTL).

Pure Python + NumPy + Pillow (zero external binaries, zero bundled proprietary fonts).
Provides:
- NFC canonical normalization for all Unicode text.
- Script detection (Cyrillic, Greek, Japanese, Korean, Chinese, Arabic, Hebrew, other).
- Exact SFNT TrueType/OpenType ``cmap`` (Format 4 & 12, ``.ttf``/``.otf``/``.ttc``)
  inspection so every rendered character is guaranteed to have a real glyph
  (zero ``.notdef`` tofu boxes).
- RTL visual reordering + pure-Python Arabic contextual shaping fallback when
  Pillow's optional ``raqm`` backend is unavailable.
- Per-instance organic handwriting physics (style-matched slant/shear, smooth 2D
  wobble/tremor displacement, paper-tooth grain, and capillary ink pooling) so
  consecutive identical characters are never pixel-identical.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from .stroke_engine import _normalize_rgb


# ---------------------------------------------------------------------------
# NFC normalization & script detection
# ---------------------------------------------------------------------------

def normalize_nfc(text: str) -> str:
    """Return NFC-normalized Unicode string."""
    if not text:
        return ""
    return unicodedata.normalize("NFC", text)


def detect_script(ch: str) -> str:
    """Classify a single Unicode character into a rendering script bucket."""
    if not ch:
        return "latin"
    cp = ord(ch)
    if cp < 0x0250:
        return "latin"
    # Latin Extended Additional / B / etc.
    if (0x0250 <= cp <= 0x036F) or (0x1E00 <= cp <= 0x1EFF) or (0x2000 <= cp <= 0x206F):
        return "latin"
    # Greek & Coptic, Greek Extended
    if (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
        return "greek"
    # Cyrillic, Cyrillic Supplement, Extended A/B
    if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F):
        return "cyrillic"
    # Hebrew
    if (0x0590 <= cp <= 0x05FF) or (0xFB1D <= cp <= 0xFB4F):
        return "hebrew"
    # Arabic, Supplement, Extended, Presentation Forms
    if (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    ):
        return "arabic"
    # Japanese Kana
    if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF65 <= cp <= 0xFF9F):
        return "cjk_jp"
    # Korean Hangul
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return "cjk_kr"
    # CJK Unified Ideographs & CJK symbols/punctuation
    if (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3000 <= cp <= 0x303F)
        or (0xFF00 <= cp <= 0xFFEF)
        or (0x20000 <= cp <= 0x2A6DF)
    ):
        return "cjk_zh"
    # Musical symbols / misc symbols handled by _STROKE_FONT (Δ, ø, °)
    if ch in ("Δ", "ø", "°"):
        return "latin"
    return "other_non_latin"


def is_rtl_script(script: str) -> bool:
    return script in ("arabic", "hebrew")


def is_rtl_char(ch: str) -> bool:
    return unicodedata.bidirectional(ch) in ("R", "AL")


def segment_text_runs(text: str) -> List[Tuple[str, str]]:
    """Split NFC-normalized text into contiguous ``(script, substring)`` runs.

    Spaces and neutral punctuation stay attached to an adjacent non-Latin run
    (especially RTL runs) so word spacing and RTL visual order stay intact.
    """
    nfc = normalize_nfc(text)
    if not nfc:
        return []
    # Upgrade CJK Han characters to cjk_jp when the string contains Kana,
    # or cjk_kr when it contains Hangul, for cohesive typography.
    has_kana = any(detect_script(c) == "cjk_jp" for c in nfc)
    has_hangul = any(detect_script(c) == "cjk_kr" for c in nfc)

    char_scripts: List[str] = []
    for c in nfc:
        if c.isspace():
            char_scripts.append("space")
            continue
        sc = detect_script(c)
        if sc == "cjk_zh":
            if has_kana:
                sc = "cjk_jp"
            elif has_hangul:
                sc = "cjk_kr"
        char_scripts.append(sc)

    # Resolve spaces to neighbor script when surrounded by the same non-Latin script
    n = len(char_scripts)
    for i in range(n):
        if char_scripts[i] != "space":
            continue
        prev_sc = char_scripts[i - 1] if i > 0 else "latin"
        next_sc = next((char_scripts[j] for j in range(i + 1, n) if char_scripts[j] != "space"), "latin")
        if prev_sc == next_sc and prev_sc != "latin":
            char_scripts[i] = prev_sc
        else:
            char_scripts[i] = "latin"

    runs: List[Tuple[str, str]] = []
    cur_sc = char_scripts[0]
    buf = [nfc[0]]
    for c, sc in zip(nfc[1:], char_scripts[1:]):
        if sc == cur_sc:
            buf.append(c)
        else:
            runs.append((cur_sc, "".join(buf)))
            cur_sc = sc
            buf = [c]
    runs.append((cur_sc, "".join(buf)))
    return runs


# ---------------------------------------------------------------------------
# Pure-Python SFNT cmap parser (zero tofu boxes, supports .ttf / .otf / .ttc)
# ---------------------------------------------------------------------------

_CMAP_CACHE: Dict[Tuple[str, int], FrozenSet[int]] = {}
_FONT_INDEX_CACHE: Dict[Tuple[bool, str], Dict[str, str]] = {}
_JAZZ_FONT_INDEX_CACHE: Dict[Tuple[bool, str, str], Dict[str, str]] = {}
_PIL_FONT_CACHE: Dict[Tuple[str, int, int], ImageFont.FreeTypeFont] = {}
_HAS_RAQM: Optional[bool] = None

DEFAULT_OFL_MUSIC_FONTS_ENV: str = "HW_SCORE_SIM_OFL_FONTS_DIR"
_DEFAULT_OFL_MUSIC_DISCOVERY_DIRS: Tuple[Path, ...] = (
    Path(__file__).resolve().parent / "fonts_ofl_music",
    Path(__file__).resolve().parents[2] / "assets" / "fonts_ofl_music",
    Path(r"D:\tmp\hw_score_sim_assets\fonts_ofl_music"),
)

# Known proprietary Windows / macOS system font filenames refused under strict_open_fonts.
_PROPRIETARY_OS_FONT_NAMES: FrozenSet[str] = frozenset({
    "segoesc.ttf", "segoepr.ttf", "gabriola.ttf", "pristina.ttf", "french.ttf",
    "freestyle.ttf", "vivaldi.ttf", "kunstler.ttf", "mvboli.ttf", "inkfree.ttf",
    "comic.ttf", "comici.ttf", "palai.ttf", "georgia.ttf", "georgiai.ttf",
    "times.ttf", "timesi.ttf", "calibrii.ttf", "segoeui.ttf", "segoeuii.ttf",
    "arial.ttf", "tahoma.ttf",
    "yugothm.ttc", "yugothr.ttc", "meiryo.ttc", "msgothic.ttc", "msmincho.ttc",
    "msyh.ttc", "simsun.ttc", "simsunb.ttf", "mingliub.ttc",
    "malgun.ttf", "malgunsl.ttf", "batang.ttc", "gulim.ttc",
    "trado.ttf", "david.ttf", "nirmala.ttc", "leelawui.ttf", "ebrima.ttf",
    "snellroundhand.ttc", "bradley hand bold.ttf", "zapfino.ttf",
    "noteworthy.ttc", "times.ttc", "hiragino mincho pron.ttc", "songti.ttc",
    "applesdgothicneo.ttc", "geezapro.ttc", "arialhb.ttc",
})

_OPEN_FONT_NAME_HINTS: Tuple[str, ...] = (
    "caveat", "kalam", "patrickhand", "dancingscript", "indieflower", "reeniebeanie",
    "marckscript", "neucha", "gfsdidot", "gentiumplus", "zenkurenaido", "mashanzheng",
    "nanumpenscript", "amaticsc", "davidlibre", "arefruqaa",
    "petaluma", "musejazz", "goldenage", "improviso", "sebastian", "leland",
    "bravura", "gootville", "gutenberg1939", "leipzig", "eugene", "notomusic",
    "shantellsans", "playpensans", "architectsdaughter", "permanentmarker",
    "herrvonmuellerhoff", "fondamento", "tangerine", "shortstack",
    "noto", "dejavu", "liberation", "free", "edwin", "libertinus", "urw", "z003",
    "amiri", "nanum", "ipa", "takao", "wqy", "droid", "unbatang",
)


def is_strict_open_fonts(strict_open_fonts: Optional[bool] = None) -> bool:
    """Return True if proprietary OS fonts must be refused."""
    if strict_open_fonts is not None:
        return bool(strict_open_fonts)
    val = os.environ.get("HWSIM_STRICT_OPEN_FONTS", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _bundled_open_font_dirs() -> List[Path]:
    """Return bundled SIL OFL 1.1 font directory and optional ``os.pathsep``-separated override dirs."""
    dirs: List[Path] = []
    seen: set[Path] = set()
    env_dir = os.environ.get("HWSIM_OPEN_FONTS_DIR", "").strip()
    if env_dir:
        for raw_part in env_dir.split(os.pathsep):
            part = raw_part.strip()
            if not part:
                continue
            p = Path(part)
            if p.is_dir():
                res = p.resolve()
                if res not in seen:
                    seen.add(res)
                    dirs.append(p)
    bundled = Path(__file__).resolve().parent / "fonts_ofl"
    if bundled.is_dir():
        res = bundled.resolve()
        if res not in seen:
            seen.add(res)
            dirs.append(bundled)
    return dirs


def _jazz_open_font_dirs() -> List[Path]:
    """Return open jazz/handwritten font dirs (override env, discovered OFL pack, and bundled fonts)."""
    dirs: List[Path] = []
    seen: set[Path] = set()
    env_ofl = os.environ.get(DEFAULT_OFL_MUSIC_FONTS_ENV, "").strip()
    if env_ofl:
        for raw_part in env_ofl.split(os.pathsep):
            part = raw_part.strip()
            if not part:
                continue
            p = Path(part)
            if p.is_dir():
                res = p.resolve()
                if res not in seen:
                    seen.add(res)
                    dirs.append(p)
    else:
        for cand in _DEFAULT_OFL_MUSIC_DISCOVERY_DIRS:
            if cand.is_dir():
                res = cand.resolve()
                if res not in seen:
                    seen.add(res)
                    dirs.append(cand)
    for d in _bundled_open_font_dirs():
        try:
            res = d.resolve()
        except Exception:
            continue
        if res not in seen:
            seen.add(res)
            dirs.append(d)
    return dirs


def is_open_font_path(font_path: str | Path) -> bool:
    """Return True iff ``font_path`` is a bundled SIL OFL font or recognized open-license font."""
    p = Path(font_path)
    low_name = p.name.lower()
    if low_name in _PROPRIETARY_OS_FONT_NAMES:
        return False
    try:
        resolved = p.resolve()
        for open_dir in _bundled_open_font_dirs():
            if resolved.is_relative_to(open_dir.resolve()):
                return True
        for jazz_dir in _jazz_open_font_dirs():
            if resolved.is_relative_to(jazz_dir.resolve()):
                return True
    except Exception:
        pass
    if any(hint in low_name for hint in _OPEN_FONT_NAME_HINTS):
        return True
    norm = str(p).replace("\\", "/").lower()
    if "/windows/fonts/" in norm or "/system/library/fonts/" in norm or "/library/fonts/" in norm:
        return False
    return False


def _has_raqm() -> bool:
    global _HAS_RAQM
    if _HAS_RAQM is None:
        try:
            _HAS_RAQM = bool(features.check("raqm"))
        except Exception:
            _HAS_RAQM = False
    return _HAS_RAQM


def _parse_cmap_table(data: bytes, cmap_offset: int, cmap_len: int) -> FrozenSet[int]:
    """Parse SFNT ``cmap`` Format 4 (BMP) and Format 12 (full Unicode) subtables."""
    if cmap_offset + 4 > len(data) or cmap_len < 4:
        return frozenset()
    _, num_tables = struct.unpack_from(">HH", data, cmap_offset)
    codepoints: set[int] = set()
    rec_base = cmap_offset + 4
    for i in range(num_tables):
        rec_off = rec_base + i * 8
        if rec_off + 8 > len(data):
            break
        platform_id, encoding_id, sub_rel = struct.unpack_from(">HHI", data, rec_off)
        # Unicode (0) or Windows Unicode BMP/full (3, 1 or 3, 10)
        if not (platform_id == 0 or (platform_id == 3 and encoding_id in (1, 10))):
            continue
        sub_off = cmap_offset + sub_rel
        if sub_off + 4 > len(data):
            continue
        fmt = struct.unpack_from(">H", data, sub_off)[0]
        if fmt == 4 and sub_off + 14 <= len(data):
            seg_count_x2 = struct.unpack_from(">H", data, sub_off + 6)[0]
            seg_count = seg_count_x2 // 2
            end_off = sub_off + 14
            start_off = end_off + seg_count_x2 + 2
            delta_off = start_off + seg_count_x2
            range_off = delta_off + seg_count_x2
            if range_off + seg_count_x2 > len(data):
                continue
            for s in range(seg_count):
                end_code = struct.unpack_from(">H", data, end_off + 2 * s)[0]
                start_code = struct.unpack_from(">H", data, start_off + 2 * s)[0]
                if start_code == 0xFFFF and end_code == 0xFFFF:
                    continue
                id_delta = struct.unpack_from(">h", data, delta_off + 2 * s)[0]
                id_ro = struct.unpack_from(">H", data, range_off + 2 * s)[0]
                if id_ro == 0:
                    for cp in range(start_code, end_code + 1):
                        if ((cp + id_delta) & 0xFFFF) != 0:
                            codepoints.add(cp)
                else:
                    ro_pos = range_off + 2 * s
                    for cp in range(start_code, end_code + 1):
                        gid_pos = ro_pos + id_ro + 2 * (cp - start_code)
                        if gid_pos + 2 <= len(data):
                            gid = struct.unpack_from(">H", data, gid_pos)[0]
                            if gid != 0 and ((gid + id_delta) & 0xFFFF) != 0:
                                codepoints.add(cp)
        elif fmt == 12 and sub_off + 16 <= len(data):
            num_groups = struct.unpack_from(">I", data, sub_off + 12)[0]
            grp_base = sub_off + 16
            for g in range(num_groups):
                goff = grp_base + g * 12
                if goff + 12 > len(data):
                    break
                start_cp, end_cp, start_gid = struct.unpack_from(">III", data, goff)
                # Guard against malformed huge ranges
                if end_cp >= start_cp and (end_cp - start_cp) <= 0x20000:
                    for cp in range(start_cp, end_cp + 1):
                        if start_gid + (cp - start_cp) != 0:
                            codepoints.add(cp)
    return frozenset(codepoints)


def read_sfnt_cmap(font_path: str | Path, font_index: int = 0) -> FrozenSet[int]:
    """Read supported Unicode codepoints from a ``.ttf``/``.otf``/``.ttc`` font."""
    key = (str(font_path), int(font_index))
    cached = _CMAP_CACHE.get(key)
    if cached is not None:
        return cached
    result: FrozenSet[int] = frozenset()
    try:
        data = Path(font_path).read_bytes()
        if len(data) < 12:
            _CMAP_CACHE[key] = result
            return result
        tag = data[:4]
        if tag == b"ttcf":
            num_fonts = struct.unpack_from(">I", data, 8)[0]
            if font_index < 0 or font_index >= num_fonts:
                _CMAP_CACHE[key] = result
                return result
            sfnt_off = struct.unpack_from(">I", data, 12 + 4 * font_index)[0]
        else:
            if font_index != 0:
                _CMAP_CACHE[key] = result
                return result
            sfnt_off = 0
        if sfnt_off + 12 > len(data):
            _CMAP_CACHE[key] = result
            return result
        num_tables = struct.unpack_from(">H", data, sfnt_off + 4)[0]
        rec_base = sfnt_off + 12
        for i in range(num_tables):
            roff = rec_base + i * 16
            if roff + 16 > len(data):
                break
            t_tag = data[roff : roff + 4]
            if t_tag == b"cmap":
                t_off, t_len = struct.unpack_from(">II", data, roff + 8)
                result = _parse_cmap_table(data, t_off, t_len)
                break
    except Exception:
        result = frozenset()
    _CMAP_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# Cross-platform script-aware system font discovery
# ---------------------------------------------------------------------------

def _system_font_dirs() -> List[Path]:
    dirs: List[Path] = []
    if sys.platform.startswith("win"):
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        dirs.append(win_dir / "Fonts")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
    elif sys.platform == "darwin":
        dirs.extend([
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
        ])
    else:
        dirs.extend([
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts",
            Path.home() / ".fonts",
        ])
    return [d for d in dirs if d.is_dir()]


def _get_font_file_index(*, strict_open_fonts: Optional[bool] = None) -> Dict[str, str]:
    """Build a lowercase basename -> full path index of bundled SIL OFL and system fonts.

    Bundled SIL OFL 1.1 fonts (``fonts_ofl/``) and ``HWSIM_OPEN_FONTS_DIR`` are indexed
    first so they always take precedence over OS system fonts. When ``strict_open_fonts``
    is active (argument or ``HWSIM_STRICT_OPEN_FONTS=1``), proprietary Windows/macOS fonts
    are excluded.
    """
    strict = is_strict_open_fonts(strict_open_fonts)
    env_key = os.environ.get("HWSIM_OPEN_FONTS_DIR", "").strip()
    cache_key = (strict, env_key)
    cached = _FONT_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    idx: Dict[str, str] = {}
    # 1. Bundled & user-injected SIL OFL 1.1 fonts (always first, sorted for cross-OS determinism)
    for root_dir in _bundled_open_font_dirs():
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames.sort()
                for fn in sorted(filenames):
                    low = fn.lower()
                    if low.endswith((".ttf", ".ttc", ".otf")) and low not in idx:
                        idx[low] = os.path.join(dirpath, fn)
        except Exception:
            continue

    # 2. System fonts (filtered to open-licensed fonts only when strict=True, sorted for determinism)
    for root_dir in _system_font_dirs():
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames.sort()
                for fn in sorted(filenames):
                    low = fn.lower()
                    if low.endswith((".ttf", ".ttc", ".otf")) and low not in idx:
                        full = os.path.join(dirpath, fn)
                        if strict and not is_open_font_path(full):
                            continue
                        idx[low] = full
        except Exception:
            continue

    _FONT_INDEX_CACHE[cache_key] = idx
    return idx


def get_jazz_font_file_index(*, strict_open_fonts: Optional[bool] = None) -> Dict[str, str]:
    """Build a lowercase basename -> full path index including jazz/handwritten OFL-1.1 fonts."""
    strict = is_strict_open_fonts(strict_open_fonts)
    env_open = os.environ.get("HWSIM_OPEN_FONTS_DIR", "").strip()
    env_ofl = os.environ.get(DEFAULT_OFL_MUSIC_FONTS_ENV, "").strip()
    cache_key = (strict, env_open, env_ofl)
    cached = _JAZZ_FONT_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    idx: Dict[str, str] = {}
    for root_dir in _jazz_open_font_dirs():
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames.sort()
                for fn in sorted(filenames):
                    low = fn.lower()
                    if low.endswith((".ttf", ".ttc", ".otf")) and low not in idx:
                        idx[low] = os.path.join(dirpath, fn)
        except Exception:
            continue

    base_idx = _get_font_file_index(strict_open_fonts=strict)
    for low, full in base_idx.items():
        if low not in idx:
            idx[low] = full

    _JAZZ_FONT_INDEX_CACHE[cache_key] = idx
    return idx


JAZZ_CHORD_FONT_CANDIDATES: Tuple[str, ...] = (
    "petalumascript.otf",
    "musejazztext.otf",
    "goldenage.otf",
    "permanentmarker-regular.ttf",
    "architectsdaughter-regular.ttf",
    "playpensans[wght].ttf",
    "shantellsans[bnce,infm,spac,wght].ttf",
    "shantellsans-italic[bnce,infm,spac,wght].ttf",
    "shortstack-regular.ttf",
)

_JAZZ_BUNDLED_FALLBACKS: Tuple[str, ...] = (
    "patrickhand-regular.ttf",
    "kalam-regular.ttf",
    "caveat-regular.ttf",
    "indieflower-regular.ttf",
    "neucha-regular.ttf",
)


# Script-prioritized candidate font lists (open SIL OFL / permissive fonts FIRST)
_SCRIPT_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "latin": (
        # Bundled SIL OFL 1.1 & open-license fonts first
        "caveat-regular.ttf", "kalam-regular.ttf", "patrickhand-regular.ttf",
        "dancingscript-regular.ttf", "indieflower-regular.ttf", "reeniebeanie-regular.ttf",
        "marckscript-regular.ttf", "neucha-regular.ttf", "gentiumplus-regular.ttf",
        "gfsdidot-regular.ttf", "amaticsc-regular.ttf", "davidlibre-regular.ttf",
        "notoserif-italic.ttf", "notoserif-regular.ttf", "dejavuserif-italic.ttf",
        "dejavuserif.ttf", "freeserifitalic.ttf", "freeserif.ttf",
        "liberationserif-italic.ttf", "liberationserif-regular.ttf",
        "notosans-regular.ttf", "dejavusans.ttf", "freesans.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "segoesc.ttf", "segoepr.ttf", "gabriola.ttf", "georgiai.ttf", "timesi.ttf",
        "georgia.ttf", "times.ttf", "calibrii.ttf", "segoeuii.ttf", "segoeui.ttf",
        "arial.ttf", "tahoma.ttf", "times.ttc",
    ),
    "cyrillic": (
        # Bundled SIL OFL 1.1 & open-license fonts first
        "caveat-regular.ttf", "marckscript-regular.ttf", "neucha-regular.ttf",
        "gentiumplus-regular.ttf",
        "notoserif-italic.ttf", "notoserif-regular.ttf", "dejavuserif-italic.ttf",
        "dejavuserif.ttf", "freeserifitalic.ttf", "freeserif.ttf",
        "liberationserif-italic.ttf", "liberationserif-regular.ttf",
        "notosans-regular.ttf", "dejavusans.ttf", "freesans.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "segoesc.ttf", "segoepr.ttf", "gabriola.ttf", "georgiai.ttf", "timesi.ttf",
        "georgia.ttf", "times.ttf", "calibrii.ttf", "segoeuii.ttf", "segoeui.ttf",
        "arial.ttf", "tahoma.ttf", "times.ttc",
    ),
    "greek": (
        # Bundled SIL OFL 1.1 & open-license fonts first (patrickhand & reeniebeanie removed: 4/55 Greek glyphs only)
        "gfsdidot-regular.ttf", "gentiumplus-regular.ttf",
        "notoserif-italic.ttf", "notoserif-regular.ttf", "dejavuserif-italic.ttf",
        "dejavuserif.ttf", "freeserifitalic.ttf", "freeserif.ttf",
        "notosans-regular.ttf", "dejavusans.ttf", "freesans.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "segoesc.ttf", "segoepr.ttf", "gabriola.ttf", "georgiai.ttf", "timesi.ttf",
        "georgia.ttf", "times.ttf", "segoeuii.ttf", "segoeui.ttf", "arial.ttf",
        "tahoma.ttf", "times.ttc",
    ),
    "cjk_jp": (
        # Bundled SIL OFL 1.1 & open-license CJK fonts first
        "zenkurenaido-regular.ttf",
        "notoserifcjk-regular.ttc", "notosanscjk-regular.ttc",
        "notoserifcjkjp-regular.otf", "notosanscjkjp-regular.otf",
        "ipam.ttf", "ipag.ttf", "takao-mincho.ttf", "wqy-zenhei.ttc",
        "droidsansfallbackfull.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "yugothm.ttc", "yugothr.ttc", "meiryo.ttc", "msgothic.ttc", "msmincho.ttc",
        "msyh.ttc", "simsun.ttc", "hiragino mincho pron.ttc", "songti.ttc",
    ),
    "cjk_kr": (
        # Bundled SIL OFL 1.1 & open-license Korean fonts first
        "nanumpenscript-regular.ttf",
        "notoserifcjk-regular.ttc", "notosanscjk-regular.ttc",
        "notoserifcjkr-regular.otf", "notosanscjkkr-regular.otf",
        "nanummyungjo.ttf", "nanumgothic.ttf", "unbatang.ttf",
        "droidsansfallbackfull.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "malgunsl.ttf", "malgun.ttf", "batang.ttc", "gulim.ttc", "applesdgothicneo.ttc",
    ),
    "cjk_zh": (
        # Bundled SIL OFL 1.1 & open-license Chinese fonts first
        "mashanzheng-regular.ttf",
        "notoserifcjk-regular.ttc", "notosanscjk-regular.ttc",
        "notoserifcjksc-regular.otf", "notosanscjksc-regular.otf",
        "wqy-zenhei.ttc", "wqy-microhei.ttc", "droidsansfallbackfull.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "simsun.ttc", "msyh.ttc", "mingliub.ttc", "simsunb.ttf", "yugothr.ttc",
        "songti.ttc",
    ),
    "arabic": (
        # Bundled SIL OFL 1.1 & open-license Arabic fonts first
        "arefruqaa-regular.ttf", "amiri-regular.ttf",
        "notonaskharabic-regular.ttf", "notosansarabic-regular.ttf",
        "dejavusans.ttf", "freeserif.ttf", "freesans.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "segoeui.ttf", "tahoma.ttf", "arial.ttf", "times.ttf", "trado.ttf",
        "geezapro.ttc",
    ),
    "hebrew": (
        # Bundled SIL OFL 1.1 & open-license Hebrew fonts first
        "amaticsc-regular.ttf", "davidlibre-regular.ttf",
        "notoserifhebrew-regular.ttf", "notosanshebrew-regular.ttf",
        "dejavusans.ttf", "freeserif.ttf", "freesans.ttf",
        # OS fallbacks (refused under strict_open_fonts)
        "segoeui.ttf", "tahoma.ttf", "arial.ttf", "times.ttf", "david.ttf",
        "arialhb.ttc",
    ),
    "other_non_latin": (
        "notosans-regular.ttf", "notoserif-regular.ttf", "dejavusans.ttf",
        "freesans.ttf", "droidsansfallbackfull.ttf",
        "nirmala.ttc", "leelawui.ttf", "ebrima.ttf", "segoeui.ttf", "arial.ttf",
    ),
}


def permute_script_fonts(
    script: str,
    seed: Optional[int],
    *,
    strict_open_fonts: Optional[bool] = None,
) -> List[str]:
    """Return deterministically permuted candidate font basenames for ``script``.

    Collects eligible open/OFL fonts (from ``_SCRIPT_FONT_CANDIDATES[script]`` plus any
    extra fonts injected via ``HWSIM_OPEN_FONTS_DIR`` / ``fonts_ofl``) into an open tier
    and OS fallbacks into a secondary tier. When ``seed`` is provided, shuffles the open
    tier deterministically so scribes sample across ALL eligible OFL fonts instead of
    collapsing 100% to index ``0``.
    """
    strict = is_strict_open_fonts(strict_open_fonts)
    font_index_map = _get_font_file_index(strict_open_fonts=strict)
    if not font_index_map:
        return []

    raw_candidates: List[str] = list(_SCRIPT_FONT_CANDIDATES.get(script, ()))
    # Include any extra open fonts from HWSIM_OPEN_FONTS_DIR / fonts_ofl so injected
    # font packs (e.g. text_distinctive, text_multilingual) participate in permutation.
    open_dirs_resolved: List[Path] = []
    for d in _bundled_open_font_dirs():
        try:
            open_dirs_resolved.append(d.resolve())
        except Exception:
            continue
    seen_low = {c.lower() for c in raw_candidates}
    extra_open: List[str] = []
    # Script-representative codepoint probes & CJK/RTL exclusion tags so CJK/Arabic/Hebrew
    # fonts injected into fonts_ofl/ never hijack Latin/Cyrillic/Greek runs.
    _SCRIPT_PROBES: Dict[str, Tuple[int, ...]] = {
        "latin": (0x0041, 0x0061, 0x0065),
        "cyrillic": (0x0410, 0x0430, 0x0435),
        "greek": (0x0391, 0x03B1, 0x03B5),
        "cjk_jp": (0x3042, 0x30A2),
        "cjk_kr": (0xAC00, 0xD55C),
        "cjk_zh": (0x4E2D, 0x6587),
        "arabic": (0x0627, 0x0628),
        "hebrew": (0x05D0, 0x05D1),
    }
    _NON_EU_FONT_HINTS = (
        "cjk", "han", "kurenaido", "mashanzheng", "nanumpen", "nanum", "ipa", "wqy",
        "takao", "arabic", "amiri", "ruqaa", "hebrew", "david",
    )
    probes = _SCRIPT_PROBES.get(script, ())
    if open_dirs_resolved:
        for low_name, full_path in sorted(font_index_map.items()):
            if low_name in seen_low:
                continue
            try:
                res_p = Path(full_path).resolve()
                if not any(res_p.is_relative_to(od) for od in open_dirs_resolved):
                    continue
                if script in ("latin", "cyrillic", "greek") and any(h in low_name for h in _NON_EU_FONT_HINTS):
                    continue
                if probes:
                    cmap = read_sfnt_cmap(full_path, 0)
                    if not all(cp in cmap for cp in probes):
                        continue
                extra_open.append(low_name)
                seen_low.add(low_name)
            except Exception:
                continue
    raw_candidates.extend(extra_open)

    # Append general fallbacks if not already present
    for fb in _SCRIPT_FONT_CANDIDATES["other_non_latin"]:
        if fb.lower() not in seen_low:
            raw_candidates.append(fb)
            seen_low.add(fb.lower())

    open_tier: List[str] = []
    os_tier: List[str] = []
    for fn in raw_candidates:
        low = fn.lower()
        path = font_index_map.get(low)
        if not path:
            continue
        if is_open_font_path(path):
            open_tier.append(low)
        elif not strict:
            os_tier.append(low)

    if seed is not None and len(open_tier) > 1:
        digest = hashlib.sha256(f"font_perm:{script}:{int(seed)}".encode("utf-8")).digest()
        perm_seed = int.from_bytes(digest[:8], "big")
        perm_rng = np.random.default_rng(perm_seed)
        order = perm_rng.permutation(len(open_tier))
        open_tier = [open_tier[int(i)] for i in order]

    return open_tier + os_tier


def resolve_font_for_char(
    ch: str,
    script: str,
    *,
    bold: bool = False,
    italic: bool = False,
    strict_open_fonts: Optional[bool] = None,
    seed: Optional[int] = None,
    preferred_font: Optional[str] = None,
) -> Optional[Tuple[str, int]]:
    """Find a TrueType/OpenType font whose ``cmap`` strictly covers ``ch``.

    When ``preferred_font`` is given (basename or full path), tries it first if its
    ``cmap`` covers ``ch`` and it satisfies ``strict_open_fonts``. When ``seed`` is
    given, deterministically permutes all eligible OFL candidate fonts for ``script``
    via ``permute_script_fonts(script, seed)`` to prevent 1-font collapse.
    """
    cp = ord(ch)
    strict = is_strict_open_fonts(strict_open_fonts)
    font_index_map = _get_font_file_index(strict_open_fonts=strict)
    if not font_index_map:
        return None

    # 0. Explicit preferred_font check (basename or full path)
    if preferred_font:
        pref_str = str(preferred_font).strip()
        pref_path: Optional[str] = None
        if os.path.isfile(pref_str):
            pref_path = pref_str
        else:
            pref_path = font_index_map.get(Path(pref_str).name.lower())
        if pref_path and (not strict or is_open_font_path(pref_path)):
            cmap = read_sfnt_cmap(pref_path, 0)
            if cp in cmap:
                return (pref_path, 0)

    candidates = permute_script_fonts(script, seed, strict_open_fonts=strict)

    # First pass: prioritized (and optionally permuted) script candidates
    for fn in candidates:
        path = font_index_map.get(fn.lower())
        if not path:
            continue
        if strict and not is_open_font_path(path):
            continue
        cmap = read_sfnt_cmap(path, 0)
        if cp in cmap:
            return (path, 0)

    # Second pass: scan any Noto/CJK/DejaVu/Free font installed under Linux subdirs (sorted)
    for low_name, path in sorted(font_index_map.items()):
        if strict and not is_open_font_path(path):
            continue
        if any(k in low_name for k in ("noto", "dejavu", "free", "cjk", "arabic", "hebrew", "han", "nanum", "ipa")):
            cmap = read_sfnt_cmap(path, 0)
            if cp in cmap:
                return (path, 0)
    return None


def resolve_font_for_text(
    text: str,
    script: str,
    *,
    bold: bool = False,
    italic: bool = False,
    strict_open_fonts: Optional[bool] = None,
    seed: Optional[int] = None,
    preferred_font: Optional[str] = None,
) -> Optional[Tuple[str, int]]:
    """Find a font whose ``cmap`` covers ALL non-whitespace codepoints in ``text``.

    Falls back to ``resolve_font_for_char`` on the first non-space character only if no
    candidate font covers the entire cluster/run.
    """
    req_cps = sorted({ord(c) for c in text if not c.isspace()})
    if not req_cps:
        return None
    if len(req_cps) == 1:
        return resolve_font_for_char(
            chr(req_cps[0]),
            script,
            bold=bold,
            italic=italic,
            strict_open_fonts=strict_open_fonts,
            seed=seed,
            preferred_font=preferred_font,
        )
    strict = is_strict_open_fonts(strict_open_fonts)
    font_index_map = _get_font_file_index(strict_open_fonts=strict)
    if not font_index_map:
        return None

    if preferred_font:
        pref_str = str(preferred_font).strip()
        pref_path = pref_str if os.path.isfile(pref_str) else font_index_map.get(Path(pref_str).name.lower())
        if pref_path and (not strict or is_open_font_path(pref_path)):
            cmap = read_sfnt_cmap(pref_path, 0)
            if all(cp in cmap for cp in req_cps):
                return (pref_path, 0)

    candidates = permute_script_fonts(script, seed, strict_open_fonts=strict)
    for fn in candidates:
        path = font_index_map.get(fn.lower())
        if not path or (strict and not is_open_font_path(path)):
            continue
        cmap = read_sfnt_cmap(path, 0)
        if all(cp in cmap for cp in req_cps):
            return (path, 0)

    for low_name, path in sorted(font_index_map.items()):
        if strict and not is_open_font_path(path):
            continue
        if any(k in low_name for k in ("noto", "dejavu", "free", "cjk", "arabic", "hebrew", "han", "nanum", "ipa")):
            cmap = read_sfnt_cmap(path, 0)
            if all(cp in cmap for cp in req_cps):
                return (path, 0)

    probe_ch = next((c for c in text if not c.isspace()), text[0])
    return resolve_font_for_char(
        probe_ch,
        script,
        bold=bold,
        italic=italic,
        strict_open_fonts=strict_open_fonts,
        seed=seed,
        preferred_font=preferred_font,
    )


def resolve_jazz_font_for_text(
    text: str,
    *,
    strict_open_fonts: Optional[bool] = None,
    seed: Optional[int] = None,
    preferred_font: Optional[str] = None,
) -> Optional[Tuple[str, int]]:
    """Resolve an OFL-1.1/Apache-2.0 jazz or handwritten font covering all chars in ``text``.

    Prioritizes external/discovered jazz fonts (``PetalumaScript``, ``MuseJazzText``,
    ``GoldenAge``, ``PermanentMarker``, ``ArchitectsDaughter``, ``PlaypenSans``,
    ``ShantellSans``, ``ShortStack``) when available, and gracefully falls back to
    bundled ``fonts_ofl/`` handwriting fonts when absent.
    """
    req_cps = sorted({ord(c) for c in text if not c.isspace()})
    if not req_cps:
        return None
    strict = is_strict_open_fonts(strict_open_fonts)
    font_index_map = get_jazz_font_file_index(strict_open_fonts=strict)
    if not font_index_map:
        return None

    if preferred_font:
        pref_str = str(preferred_font).strip()
        pref_path = pref_str if os.path.isfile(pref_str) else font_index_map.get(Path(pref_str).name.lower())
        if pref_path and (not strict or is_open_font_path(pref_path)):
            cmap = read_sfnt_cmap(pref_path, 0)
            if all(cp in cmap for cp in req_cps):
                return (pref_path, 0)

    jazz_tier = [fn for fn in JAZZ_CHORD_FONT_CANDIDATES if fn in font_index_map]
    fallback_tier = [fn for fn in _JAZZ_BUNDLED_FALLBACKS if fn in font_index_map]
    if seed is not None:
        if len(jazz_tier) > 1:
            digest = hashlib.sha256(f"jazz_font_perm:{int(seed)}".encode("utf-8")).digest()
            perm_rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            jazz_tier = [jazz_tier[int(i)] for i in perm_rng.permutation(len(jazz_tier))]
        if len(fallback_tier) > 1:
            digest = hashlib.sha256(f"jazz_fb_perm:{int(seed)}".encode("utf-8")).digest()
            perm_rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            fallback_tier = [fallback_tier[int(i)] for i in perm_rng.permutation(len(fallback_tier))]

    for fn in jazz_tier + fallback_tier:
        path = font_index_map.get(fn)
        if not path:
            continue
        if strict and not is_open_font_path(path):
            continue
        cmap = read_sfnt_cmap(path, 0)
        if all(cp in cmap for cp in req_cps):
            return (path, 0)
    return None


def _load_pil_font(font_path: str, font_index: int, px_size: int) -> Optional[ImageFont.FreeTypeFont]:
    key = (font_path, int(font_index), int(px_size))
    cached = _PIL_FONT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        font = ImageFont.truetype(font_path, size=max(6, int(px_size)), index=int(font_index))
        _PIL_FONT_CACHE[key] = font
        return font
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Pure-Python Arabic contextual shaping & RTL visual ordering fallback
# ---------------------------------------------------------------------------

# (isolated, final, initial, medial) Unicode Presentation Forms-B
_ARABIC_FORMS: Dict[str, Tuple[str, str, Optional[str], Optional[str]]] = {
    "\u0621": ("\ufe80", "\ufe80", None, None),          # HAMZA
    "\u0622": ("\ufe81", "\ufe82", None, None),          # ALEF WITH MADDA
    "\u0623": ("\ufe83", "\ufe84", None, None),          # ALEF WITH HAMZA ABOVE
    "\u0624": ("\ufe85", "\ufe86", None, None),          # WAW WITH HAMZA
    "\u0625": ("\ufe87", "\ufe88", None, None),          # ALEF WITH HAMZA BELOW
    "\u0626": ("\ufe89", "\ufe8a", "\ufe8b", "\ufe8c"),  # YEH WITH HAMZA
    "\u0627": ("\ufe8d", "\ufe8e", None, None),          # ALEF
    "\u0628": ("\ufe8f", "\ufe90", "\ufe91", "\ufe92"),  # BEH
    "\u0629": ("\ufe93", "\ufe94", None, None),          # TEH MARBUTA
    "\u062a": ("\ufe95", "\ufe96", "\ufe97", "\ufe98"),  # TEH
    "\u062b": ("\ufe99", "\ufe9a", "\ufe9b", "\ufe9c"),  # THEH
    "\u062c": ("\ufe9d", "\ufe9e", "\ufe9f", "\ufea0"),  # JEEM
    "\u062d": ("\ufea1", "\ufea2", "\ufea3", "\ufea4"),  # HAH
    "\u062e": ("\ufea5", "\ufea6", "\ufea7", "\ufea8"),  # KHAH
    "\u062f": ("\ufea9", "\ufeaa", None, None),          # DAL
    "\u0630": ("\ufeab", "\ufeac", None, None),          # THAL
    "\u0631": ("\ufead", "\ufeae", None, None),          # REH
    "\u0632": ("\ufeaf", "\ufeb0", None, None),          # ZAIN
    "\u0633": ("\ufeb1", "\ufeb2", "\ufeb3", "\ufeb4"),  # SEEN
    "\u0634": ("\ufeb5", "\ufeb6", "\ufeb7", "\ufeb8"),  # SHEEN
    "\u0635": ("\ufeb9", "\ufeba", "\ufebb", "\ufebc"),  # SAD
    "\u0636": ("\ufebd", "\ufebe", "\ufebf", "\ufec0"),  # DAD
    "\u0637": ("\ufec1", "\ufec2", "\ufec3", "\ufec4"),  # TAH
    "\u0638": ("\ufec5", "\ufec6", "\ufec7", "\ufec8"),  # ZAH
    "\u0639": ("\ufec9", "\ufeca", "\ufecb", "\ufecc"),  # AIN
    "\u063a": ("\ufecd", "\ufece", "\ufecf", "\ufed0"),  # GHAIN
    "\u0640": ("\u0640", "\u0640", "\u0640", "\u0640"),  # TATWEEL
    "\u0641": ("\ufed1", "\ufed2", "\ufed3", "\ufed4"),  # FEH
    "\u0642": ("\ufed5", "\ufed6", "\ufed7", "\ufed8"),  # QAF
    "\u0643": ("\ufed9", "\ufeda", "\ufedb", "\ufedc"),  # KAF
    "\u0644": ("\ufedd", "\ufede", "\ufedf", "\ufee0"),  # LAM
    "\u0645": ("\ufee1", "\ufee2", "\ufee3", "\ufee4"),  # MEEM
    "\u0646": ("\ufee5", "\ufee6", "\ufee7", "\ufee8"),  # NOON
    "\u0647": ("\ufee9", "\ufeea", "\ufeeb", "\ufeec"),  # HEH
    "\u0648": ("\ufeed", "\ufeee", None, None),          # WAW
    "\u0649": ("\ufeef", "\ufef0", None, None),          # ALEF MAKSURA
    "\u064a": ("\ufef1", "\ufef2", "\ufef3", "\ufef4"),  # YEH
}

_LAM_ALEF_LIGATURES: Dict[str, Tuple[str, str]] = {
    "\u0622": ("\ufef5", "\ufef6"),
    "\u0623": ("\ufef7", "\ufef8"),
    "\u0625": ("\ufef9", "\ufefa"),
    "\u0627": ("\ufefb", "\ufefc"),
}


def shape_arabic_basic(text: str) -> str:
    """Apply basic contextual Arabic Presentation Forms-B shaping (pure Python)."""
    if not text:
        return ""
    chars = list(text)
    out: List[str] = []
    n = len(chars)
    i = 0
    while i < n:
        ch = chars[i]
        if unicodedata.category(ch) == "Mn":
            out.append(ch)
            i += 1
            continue
        forms = _ARABIC_FORMS.get(ch)
        if forms is None:
            out.append(ch)
            i += 1
            continue
        # Look backward for previous base char
        prev_base = None
        for j in range(i - 1, -1, -1):
            if unicodedata.category(chars[j]) != "Mn":
                prev_base = chars[j]
                break
        # Look forward for next base char
        next_idx = None
        for j in range(i + 1, n):
            if unicodedata.category(chars[j]) != "Mn":
                next_idx = j
                break
        prev_joins = bool(prev_base and prev_base in _ARABIC_FORMS and _ARABIC_FORMS[prev_base][2] is not None)
        # Lam-Alef ligature check
        if ch == "\u0644" and next_idx is not None and chars[next_idx] in _LAM_ALEF_LIGATURES:
            lig_iso, lig_fin = _LAM_ALEF_LIGATURES[chars[next_idx]]
            out.append(lig_fin if prev_joins else lig_iso)
            # Keep any marks between Lam and Alef
            for m_i in range(i + 1, next_idx):
                out.append(chars[m_i])
            i = next_idx + 1
            continue
        next_joins = bool(next_idx is not None and chars[next_idx] in _ARABIC_FORMS)
        iso, fin, ini, med = forms
        if prev_joins and next_joins and med is not None:
            out.append(med)
        elif prev_joins:
            out.append(fin)
        elif next_joins and ini is not None:
            out.append(ini)
        else:
            out.append(iso)
        i += 1
    return "".join(out)


def _reverse_rtl_clusters(text: str) -> str:
    """Reverse visual order of RTL text while keeping combining marks attached to their base."""
    clusters: List[str] = []
    for ch in text:
        if clusters and unicodedata.category(ch) == "Mn":
            clusters[-1] += ch
        else:
            clusters.append(ch)
    clusters.reverse()
    return "".join(clusters)


def prepare_rtl_visual(text: str, script: str) -> Tuple[str, bool]:
    """Prepare an RTL run for Pillow rendering.

    Returns ``(render_text, use_pillow_rtl_direction)``.
    """
    if not is_rtl_script(script):
        return text, False
    if _has_raqm():
        return text, True
    shaped = shape_arabic_basic(text) if script == "arabic" else text
    return _reverse_rtl_clusters(shaped), False


# ---------------------------------------------------------------------------
# Organic handwriting warp & compositing onto StrokeCanvas
# ---------------------------------------------------------------------------

def _warp_glyph_mask(
    mask: np.ndarray,
    slant_deg: float,
    wobble_px: float,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply style-matched slant shear + smooth per-instance elastic handwriting wobble."""
    h, w = mask.shape
    if h < 2 or w < 2:
        return mask
    # Extra horizontal padding for slant shear
    shear = math.tan(math.radians(float(np.clip(slant_deg, -24.0, 28.0))))
    pad_x = max(2, int(math.ceil(abs(shear) * h * 0.65 + abs(wobble_px) * 2.5)))
    pad_y = max(2, int(math.ceil(abs(wobble_px) * 2.5)))
    out_h = h + 2 * pad_y
    out_w = w + 2 * pad_x

    yy, xx = np.meshgrid(
        np.arange(out_h, dtype=np.float32),
        np.arange(out_w, dtype=np.float32),
        indexing="ij",
    )
    # Center around vertical midline for slant
    cy = float(out_h) * 0.5
    src_x = (xx - float(pad_x)) + (yy - cy) * float(shear)
    src_y = yy - float(pad_y)

    # Smooth low-frequency organic handwriting wobble (never identical between instances)
    amp = float(np.clip(wobble_px, 0.25, max(0.8, h * 0.045)))
    freq_y = float(np_rng.uniform(0.08, 0.18))
    freq_x = float(np_rng.uniform(0.08, 0.18))
    ph_x = float(np_rng.uniform(0.0, 2.0 * math.pi))
    ph_y = float(np_rng.uniform(0.0, 2.0 * math.pi))
    src_x = src_x + amp * np.sin(yy * freq_y + ph_x) + (amp * 0.35) * np.cos(xx * freq_x + ph_y)
    src_y = src_y + (amp * 0.75) * np.sin(xx * freq_x + ph_y)

    # Bilinear interpolation (pure NumPy)
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    fx = (src_x - x0).astype(np.float32)
    fy = (src_y - y0).astype(np.float32)

    valid00 = (x0 >= 0) & (x0 < w) & (y0 >= 0) & (y0 < h)
    valid10 = (x0 + 1 >= 0) & (x0 + 1 < w) & (y0 >= 0) & (y0 < h)
    valid01 = (x0 >= 0) & (x0 < w) & (y0 + 1 >= 0) & (y0 + 1 < h)
    valid11 = (x0 + 1 >= 0) & (x0 + 1 < w) & (y0 + 1 >= 0) & (y0 + 1 < h)

    cx0 = np.clip(x0, 0, w - 1)
    cx1 = np.clip(x0 + 1, 0, w - 1)
    cy0 = np.clip(y0, 0, h - 1)
    cy1 = np.clip(y0 + 1, 0, h - 1)

    v00 = np.where(valid00, mask[cy0, cx0], 0.0)
    v10 = np.where(valid10, mask[cy0, cx1], 0.0)
    v01 = np.where(valid01, mask[cy1, cx0], 0.0)
    v11 = np.where(valid11, mask[cy1, cx1], 0.0)

    out = (
        v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _draw_fallback_cursive_char(
    canvas: Any,
    stroke_mod: Any,
    ch: str,
    x: float,
    y_baseline: float,
    size_px: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    stroke_w: float,
) -> float:
    """Zero-tofu procedural brush/cursive fallback when no system font covers ``ch``."""
    char_rng = np.random.default_rng((ord(ch) * 2654435761) & 0xFFFFFFFF)
    n_strokes = 2 if ord(ch) < 0x3000 else 3
    adv = size_px * (0.68 if ord(ch) < 0x3000 else 0.92)
    for _ in range(n_strokes):
        n_pts = int(char_rng.integers(3, 6))
        xs = x + char_rng.uniform(0.08, 0.85, size=n_pts) * adv + np_rng.normal(0.0, size_px * 0.03, size=n_pts)
        ys = y_baseline + char_rng.uniform(-0.72, 0.05, size=n_pts) * size_px + np_rng.normal(0.0, size_px * 0.03, size=n_pts)
        pts = np.stack([xs, ys], axis=-1).astype(np.float64)
        stroke_mod.draw_calligraphic_polyline(canvas, pts, ink_rgb, stroke_w, style, kind="text")
    return x + adv


def _composite_warped_mask(
    canvas: Any,
    mask_alpha: np.ndarray,
    x_left: int,
    y_top: int,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
) -> None:
    """Apply paper-tooth & capillary pooling modulation and composite onto ``StrokeCanvas``."""
    mh, mw = mask_alpha.shape
    ch_h = int(canvas.height)
    ch_w = int(canvas.width)
    x0 = max(0, x_left)
    y0 = max(0, y_top)
    x1 = min(ch_w, x_left + mw)
    y1 = min(ch_h, y_top + mh)
    if x1 <= x0 or y1 <= y0:
        return
    sub = mask_alpha[y0 - y_top : y1 - y_top, x0 - x_left : x1 - x_left]
    if float(sub.max()) <= 1e-4:
        return

    # Match StrokeCanvas paper tooth & capillary pooling ink physics
    tooth = canvas.get_tooth_patch(x0, y0, x1, y1)
    pooling = canvas.get_pooling_patch(x0, y0, x1, y1)
    dry_strength = float(np.clip(style.get("dry_brush", 0.12), 0.0, 0.65))
    tooth_mod = np.clip(1.0 - dry_strength * 0.35 * (1.0 - tooth), 0.55, 1.05).astype(np.float32)
    pool_mod = np.clip(1.0 + 0.14 * pooling, 0.80, 1.15).astype(np.float32)
    density_jit = float(np_rng.uniform(0.86, 1.0))

    alpha = np.clip(sub * tooth_mod * pool_mod * np.float32(density_jit), 0.0, 1.0).astype(np.float32)
    ink_arr = _normalize_rgb(ink_rgb)
    # Subtle per-glyph ink warmth/darkness variation
    ink_jit = np.clip(ink_arr + np_rng.normal(0.0, 0.012, size=3).astype(np.float32), 0.0, 1.0)
    canvas.composite_patch(x0, y0, x1, y1, alpha, ink_jit)


def draw_non_latin_run(
    canvas: Any,
    stroke_mod: Any,
    text: str,
    script: str,
    x: float,
    y_baseline: float,
    size_px: float,
    ink_rgb: Any,
    style: Dict[str, Any],
    np_rng: np.random.Generator,
    *,
    slant_deg: float = 6.0,
    italic: bool = False,
    bold: bool = False,
    adv_mult: float = 1.0,
    stroke_w: float = 1.2,
) -> float:
    """Render a non-Latin Unicode text run onto ``StrokeCanvas`` with zero tofu boxes."""
    if not text:
        return x

    strict_open = style.get("strict_open_fonts") if isinstance(style, dict) else None
    pref_font = style.get("preferred_unicode_font") if isinstance(style, dict) else None
    raw_fseed = style.get("font_seed") if isinstance(style, dict) else None
    if raw_fseed is not None:
        run_font_seed = int(raw_fseed)
    else:
        run_font_seed = int(np_rng.integers(0, 2**31 - 1))

    # For Arabic/Hebrew, keep RTL visual ordering intact by rendering the shaped run
    if is_rtl_script(script):
        vis_text, use_raqm_rtl = prepare_rtl_visual(text, script)
        # Pick a font that covers the full RTL run (falling back to first non-space char)
        resolved = resolve_font_for_text(
            vis_text,
            script,
            bold=bold,
            italic=italic,
            strict_open_fonts=strict_open,
            seed=run_font_seed,
            preferred_font=pref_font,
        )
        if resolved is None:
            cursor = x
            for ch in vis_text:
                if ch.isspace():
                    cursor += size_px * 0.40 * adv_mult
                else:
                    cursor = _draw_fallback_cursive_char(
                        canvas, stroke_mod, ch, cursor, y_baseline, size_px, ink_rgb, style, np_rng, stroke_w
                    )
            return cursor
        font_path, font_idx = resolved
        ss = 2
        px_sz = max(12, int(round(size_px * 1.18 * ss)))
        font = _load_pil_font(font_path, font_idx, px_sz)
        if font is None:
            return x + size_px * 0.5 * len(vis_text)
        # Render shaped RTL run at 2x supersampling
        draw_kw: Dict[str, Any] = {}
        if use_raqm_rtl:
            draw_kw["direction"] = "rtl"
        pad = max(8, int(round(size_px * 0.6 * ss)))
        dummy = Image.new("L", (4, 4), 0)
        ddraw = ImageDraw.Draw(dummy)
        bbox = ddraw.textbbox((0, 0), vis_text, font=font, **draw_kw)
        tw = max(4, int(bbox[2] - bbox[0]))
        th = max(4, int(bbox[3] - bbox[1]))
        img = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
        ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), vis_text, fill=255, font=font, **draw_kw)
        mask_hi = np.asarray(img, dtype=np.float32) / 255.0
        # Slight horizontal slant + organic wobble
        eff_slant = float(slant_deg * 0.35 + np_rng.normal(0.0, 2.0))
        wob = float(style.get("wobble_px", 0.7)) * ss * 0.75
        warped_hi = _warp_glyph_mask(mask_hi, eff_slant, wob, np_rng)
        # Downsample 2x -> 1x
        out_w = max(2, warped_hi.shape[1] // ss)
        out_h = max(2, warped_hi.shape[0] // ss)
        mask_lo = np.asarray(
            Image.fromarray(np.clip(warped_hi * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                (out_w, out_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
        y_off = int(round(y_baseline - out_h * 0.74 + float(np_rng.normal(0.0, size_px * 0.025))))
        x_off = int(round(x - (out_w - tw / ss) * 0.5))
        _composite_warped_mask(canvas, mask_lo, x_off, y_off, ink_rgb, style, np_rng)
        return x + (tw / ss) * adv_mult

    # LTR non-Latin scripts (Cyrillic, Greek, CJK, other): render per grapheme with per-char jitter
    cursor = x
    ss = 2
    px_sz = max(12, int(round(size_px * (1.05 if script.startswith("cjk") else 1.12) * ss)))
    wob_base = min(float(style.get("wobble_px", 0.7)), size_px * 0.055) * ss

    # Group combining marks with their preceding base character
    clusters: List[str] = []
    for ch in text:
        if clusters and unicodedata.category(ch) == "Mn":
            clusters[-1] += ch
        else:
            clusters.append(ch)

    for cluster in clusters:
        base_ch = cluster[0]
        if base_ch.isspace():
            cursor += size_px * 0.42 * adv_mult
            continue
        resolved = resolve_font_for_text(
            cluster,
            script,
            bold=bold,
            italic=italic,
            strict_open_fonts=strict_open,
            seed=run_font_seed,
            preferred_font=pref_font,
        )
        if resolved is None:
            cursor = _draw_fallback_cursive_char(
                canvas, stroke_mod, base_ch, cursor, y_baseline, size_px, ink_rgb, style, np_rng, stroke_w
            )
            continue
        font_path, font_idx = resolved
        # Slight per-character size jitter for organic handwriting feel
        char_px = max(10, int(round(px_sz * float(np_rng.uniform(0.95, 1.05)))))
        font = _load_pil_font(font_path, font_idx, char_px)
        if font is None:
            cursor = _draw_fallback_cursive_char(
                canvas, stroke_mod, base_ch, cursor, y_baseline, size_px, ink_rgb, style, np_rng, stroke_w
            )
            continue

        pad = max(6, int(round(size_px * 0.45 * ss)))
        dummy = Image.new("L", (4, 4), 0)
        bbox = ImageDraw.Draw(dummy).textbbox((0, 0), cluster, font=font)
        tw = int(bbox[2] - bbox[0])
        th = int(bbox[3] - bbox[1])
        if tw <= 0 or th <= 0:
            cursor += size_px * 0.45 * adv_mult
            continue

        img = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
        ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), cluster, fill=255, font=font)
        mask_hi = np.asarray(img, dtype=np.float32) / 255.0

        # CJK uses gentler slant than Cyrillic/Greek cursive
        slant_scale = 0.35 if script.startswith("cjk") else 0.85
        eff_slant = float(slant_deg * slant_scale + np_rng.normal(0.0, 2.2))
        warped_hi = _warp_glyph_mask(mask_hi, eff_slant, max(0.45, wob_base), np_rng)
        out_w = max(2, warped_hi.shape[1] // ss)
        out_h = max(2, warped_hi.shape[0] // ss)
        mask_lo = np.asarray(
            Image.fromarray(np.clip(warped_hi * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                (out_w, out_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0

        # Align glyph baseline using font metrics
        try:
            ascent, _ = font.getmetrics()
        except Exception:
            ascent = int(char_px * 0.80)
        # Position relative to y_baseline
        glyph_top_hi = bbox[1] - pad
        # Center extra warp padding
        warp_pad_y_lo = (warped_hi.shape[0] - mask_hi.shape[0]) * 0.5 / ss
        warp_pad_x_lo = (warped_hi.shape[1] - mask_hi.shape[1]) * 0.5 / ss
        y_jit = float(np_rng.normal(0.0, size_px * 0.025))
        y_off = int(round(y_baseline - (ascent - glyph_top_hi) / ss - warp_pad_y_lo + y_jit))
        x_off = int(round(cursor + (bbox[0] - pad) / ss - warp_pad_x_lo))
        _composite_warped_mask(canvas, mask_lo, x_off, y_off, ink_rgb, style, np_rng)

        try:
            adv_hi = float(font.getlength(cluster))
        except Exception:
            adv_hi = float(tw) * 1.08
        adv_lo = max(size_px * 0.35, adv_hi / ss) * adv_mult
        cursor += adv_lo + float(np_rng.normal(0.0, size_px * 0.02))

    return cursor
