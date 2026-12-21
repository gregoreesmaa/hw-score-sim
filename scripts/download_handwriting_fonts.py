#!/usr/bin/env python3
"""Download, validate, and index 110+ OFL-1.1 / Apache-2.0 handwriting fonts.

Fetches Latin handwriting, cursive, calligraphic, brush, and scrawled TTF fonts
from ``github.com/google/fonts`` across three legibility tiers:
  - ``legible``: Neat copyist / print handwriting
  - ``cursive``: Expressive 18c-20c cursive, calligraphic, and hurried script
  - ``scrawled``: Fast, dense, erratic, messy, near-illegible scrawls

Validates every font with Pillow (``ImageFont.truetype``) and extracts exact
SFNT Unicode ``cmap`` coverage for ASCII, Estonian, German, French, Italian,
Polish, and musical/copyright symbols, emitting ``FONT_MANIFEST.json`` and
``FONT_LICENSES.md`` in ``src/hw_score_sim/fonts_ofl_handwriting/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

try:
    from fontTools.ttLib import TTFont  # type: ignore
except ImportError:  # pragma: no cover - pure-Python SFNT fallback below
    TTFont = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "src" / "hw_score_sim" / "fonts_ofl_handwriting"
RAW_BASE = "https://raw.githubusercontent.com/google/fonts/main"

ALLOWED_LICENSES = {
    "OFL": "OFL-1.1",
    "APACHE2": "Apache-2.0",
}

ASCII_LOWER = set("abcdefghijklmnopqrstuvwxyz")
ASCII_UPPER = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ASCII_DIGITS = set("0123456789")
ASCII_PUNCT = set(".,!?;:-'\"()")

LANG_CHARS: Dict[str, str] = {
    "estonian": "õäöüšžÕÄÖÜŠŽ",
    "german": "äöüßÄÖÜ",
    "french": "éèêçàùâîôûëïüœæÉÈÊÇÀÙ",
    "italian": "àèéìòùÀÈÉÌÒÙ",
    "polish": "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ",
}

SYMBOL_CHARS: Tuple[str, ...] = ("♭", "♯", "♮", "∆", "°", "ø", "©")

# Ordered from most representative/cleanest per tier; deduplicated by slug.
TIER_CANDIDATES: Dict[str, List[str]] = {
    "legible": [
        "ArchitectsDaughter",
        "PatrickHand",
        "Neucha",
        "ShortStack",
        "ComingSoon",
        "ShadowsIntoLightTwo",
        "Handlee",
        "IndieFlower",
        "Mali",
        "Sriracha",
        "EduSABeginner",
        "EduTASBeginner",
        "FuzzyBubbles",
        "GochiHand",
        "WalterTurncoat",
        "Schoolbell",
        "AnnieUseYourTelescope",
        "Delius",
        "Dekko",
        "GloriaHallelujah",
        "NothingYouCouldDo",
        "Itim",
        "Salsa",
        "Tillana",
        "Merienda",
        "Courgette",
        "BadScript",
        "MarckScript",
        "CoveredByYourGrace",
        "CraftyGirls",
        "SueEllenFrancisco",
        "TheGirlNextDoor",
        "WaitingfortheSunrise",
        "SwankyandMooMoo",
        "JustAnotherHand",
        "LovedbytheKing",
        "OvertheRainbow",
        "GiveYouGlory",
        "PermanentMarker",
        "RockSalt",
        "Knewave",
        "SedgwickAve",
        "CaveatBrush",
        "Calligraffitti",
        "Fondamento",
        "Quintessential",
        "Felipa",
        "Julee",
        "KaushanScript",
        "Yellowtail",
        "Cookie",
        "Pacifico",
        "Satisfy",
        "DancingScript",
        "GrandHotel",
        "Damion",
        "LeckerliOne",
        "Norican",
        "Playball",
        "Rochester",
        "Sofia",
        "Yesteryear",
        "Charm",
        "Chilanka",
        # Over-400KB fallback candidates kept in list so size filter skips cleanly:
        "Kalam",
        "Caveat",
        "PlaypenSans",
        "ShantellSans",
        "Gaegu",
        "HiMelody",
        "Pangolin",
        "Estonia",
    ],
    "cursive": [
        "AlexBrush",
        "Allura",
        "Arizonia",
        "Bilbo",
        "BilboSwashCaps",
        "ClickerScript",
        "Engagement",
        "EuphoriaScript",
        "Italianno",
        "JimNightshade",
        "LeagueScript",
        "LoversQuarrel",
        "MeieScript",
        "Miniver",
        "Montez",
        "Niconne",
        "Parisienne",
        "PetitFormalScript",
        "PinyonScript",
        "PrincessSofia",
        "Qwigley",
        "Romanesco",
        "RougeScript",
        "Ruthie",
        "Sacramento",
        "SeaweedScript",
        "Tangerine",
        "Vibur",
        "Corinthia",
        "Ephesis",
        "FleurDeLeah",
        "Gwendolyn",
        "ImperialScript",
        "IngridDarling",
        "Inspiration",
        "LavishlyYours",
        "LoveLight",
        "LuxuriousScript",
        "MeaCulpa",
        "MonteCarlo",
        "MoonDance",
        "MsMadi",
        "MySoul",
        "OoohBaby",
        "Petemoss",
        "SendFlowers",
        "SquarePeg",
        "Tapestry",
        "TwinkleStar",
        "Updock",
        "VujahdayScript",
        "Whisper",
        "Allison",
        "Birthstone",
        "BonheurRoyale",
        "Caramel",
        "Cherish",
        "Explora",
        "JustMeAgainDownHere",
        "DawningofaNewDay",
        "CedarvilleCursive",
        "Kristi",
        # >400 KB candidates skipped cleanly by size filter:
        "GreatVibes",
        "Waterfall",
        "IslandMoments",
        "MeowScript",
        "Praise",
        "StyleScript",
        "Festive",
    ],
    "scrawled": [
        "HomemadeApple",
        "HerrVonMuellerhoff",
        "MonsieurLaDoulaise",
        "Meddon",
        "MrsSaintDelafield",
        "MrsSheppards",
        "LaBelleAurore",
        "ReenieBeanie",
        "Zeyada",
        "MissFajardose",
        "MrBedfort",
        "MrDafoe",
        "MrDeHaviland",
        "RugeBoogie",
        "Stalemate",
        "WindSong",
        "Hurricane",
        "KolkerBrush",
        "PassionsConflict",
        "PuppiesPlay",
        "QwitcherGrypen",
        "Smooch",
        "Comforter",
        "GrechenFuemen",
        "GreyQo",
        "Licorice",
        "Shalimar",
        "BeauRivage",
        "WaterBrush",
        "GrapeNuts",
        "Carattere",
        "ShadowsIntoLight",
        "SedgwickAveDisplay",
        "DrSugiyama",
        "ButterflyKids",
        "Devonshire",
        "Condiment",
        "Dynalight",
        # >400 KB candidates skipped cleanly by size filter:
        "ComforterBrush",
        "Splash",
        "Babylonica",
    ],
}


@dataclass
class FontCandidate:
    tier: str
    name_hint: str
    slug: str
    priority: int


def _read_sfnt_cmap_pure_python(data: bytes) -> Set[int]:
    """Extract Unicode codepoints from SFNT cmap Format 4 / Format 12 tables."""
    if len(data) < 12:
        return set()
    sfnt_version, num_tables = struct.unpack(">IH", data[:6])
    if sfnt_version not in (0x00010000, 0x4F54544F, 0x74727565):  # TTF / OTTO / true
        return set()

    cmap_offset = None
    cmap_length = 0
    for i in range(num_tables):
        rec_off = 12 + i * 16
        if rec_off + 16 > len(data):
            break
        tag, _chk, off, length = struct.unpack(">4sIII", data[rec_off : rec_off + 16])
        if tag == b"cmap":
            cmap_offset = off
            cmap_length = length
            break

    if cmap_offset is None or cmap_offset + 4 > len(data):
        return set()

    _ver, num_subtables = struct.unpack(">HH", data[cmap_offset : cmap_offset + 4])
    subtables: List[Tuple[int, int, int]] = []
    for i in range(num_subtables):
        off = cmap_offset + 4 + i * 8
        if off + 8 > len(data):
            break
        plat_id, enc_id, sub_off = struct.unpack(">HHI", data[off : off + 8])
        abs_off = cmap_offset + sub_off
        if abs_off + 4 <= len(data) and abs_off < cmap_offset + cmap_length:
            subtables.append((plat_id, enc_id, abs_off))

    # Prefer Unicode (0, 3/4) or Windows Unicode (3, 10/1)
    codepoints: Set[int] = set()
    for plat_id, enc_id, abs_off in subtables:
        if not (
            (plat_id == 3 and enc_id in (1, 10))
            or (plat_id == 0 and enc_id in (3, 4, 6))
        ):
            continue
        fmt = struct.unpack(">H", data[abs_off : abs_off + 2])[0]
        if fmt == 4 and abs_off + 14 <= len(data):
            length, _lang, seg_count_x2 = struct.unpack(">HHH", data[abs_off + 2 : abs_off + 8])
            seg_count = seg_count_x2 // 2
            end_off = abs_off + 14
            start_off = end_off + 2 * seg_count + 2
            id_delta_off = start_off + 2 * seg_count
            id_range_off = id_delta_off + 2 * seg_count
            if id_range_off + 2 * seg_count > len(data):
                continue
            for s in range(seg_count):
                end_code = struct.unpack(">H", data[end_off + 2 * s : end_off + 2 * s + 2])[0]
                start_code = struct.unpack(">H", data[start_off + 2 * s : start_off + 2 * s + 2])[0]
                if start_code == 0xFFFF and end_code == 0xFFFF:
                    continue
                id_delta = struct.unpack(">h", data[id_delta_off + 2 * s : id_delta_off + 2 * s + 2])[0]
                id_ro = struct.unpack(">H", data[id_range_off + 2 * s : id_range_off + 2 * s + 2])[0]
                for cp in range(start_code, min(end_code, 0xFFFE) + 1):
                    if id_ro == 0:
                        gid = (cp + id_delta) & 0xFFFF
                    else:
                        glyph_addr = id_range_off + 2 * s + id_ro + 2 * (cp - start_code)
                        if glyph_addr + 2 > abs_off + length or glyph_addr + 2 > len(data):
                            continue
                        gid = struct.unpack(">H", data[glyph_addr : glyph_addr + 2])[0]
                        if gid != 0:
                            gid = (gid + id_delta) & 0xFFFF
                    if gid != 0:
                        codepoints.add(cp)
        elif fmt == 12 and abs_off + 16 <= len(data):
            num_groups = struct.unpack(">I", data[abs_off + 12 : abs_off + 16])[0]
            grp_off = abs_off + 16
            for g in range(num_groups):
                pos = grp_off + g * 12
                if pos + 12 > len(data):
                    break
                start_cp, end_cp, _start_gid = struct.unpack(">III", data[pos : pos + 12])
                for cp in range(start_cp, min(end_cp, 0x10FFFF) + 1):
                    codepoints.add(cp)
    return codepoints


def extract_cmap_codepoints(data: bytes) -> Set[int]:
    """Extract Unicode codepoints mapped to non-zero glyphs in a TTF/OTF buffer."""
    if TTFont is not None:
        with TTFont(io.BytesIO(data), lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
            return {int(cp) for cp, gid in cmap.items() if gid and gid != ".notdef"}
    return _read_sfnt_cmap_pure_python(data)


def _fetch_bytes(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "hw-score-sim-font-fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_metadata_pb(pb_text: str) -> Dict[str, Any]:
    """Parse key fields from Google Fonts METADATA.pb textproto."""
    name_m = re.search(r'^name:\s*"([^"]+)"', pb_text, re.M)
    lic_m = re.search(r'^license:\s*"([^"]+)"', pb_text, re.M)
    cat_m = re.search(r'^category:\s*"([^"]+)"', pb_text, re.M)
    repo_m = re.search(r'repository_url:\s*"([^"]+)"', pb_text)

    # Prefer normal style weight 400 font entry
    font_blocks = re.findall(r"fonts\s*\{(.*?)\}", pb_text, re.S)
    chosen_filename: Optional[str] = None
    chosen_copyright: str = ""

    for blk in font_blocks:
        style_m = re.search(r'style:\s*"([^"]+)"', blk)
        weight_m = re.search(r"weight:\s*(\d+)", blk)
        fn_m = re.search(r'filename:\s*"([^"]+)"', blk)
        cp_m = re.search(r'copyright:\s*"([^"]+)"', blk)
        if not fn_m:
            continue
        style = style_m.group(1) if style_m else "normal"
        weight = int(weight_m.group(1)) if weight_m else 400
        if style == "normal" and weight == 400:
            chosen_filename = fn_m.group(1)
            chosen_copyright = cp_m.group(1) if cp_m else ""
            break

    if chosen_filename is None and font_blocks:
        fn_m = re.search(r'filename:\s*"([^"]+)"', font_blocks[0])
        cp_m = re.search(r'copyright:\s*"([^"]+)"', font_blocks[0])
        if fn_m:
            chosen_filename = fn_m.group(1)
            chosen_copyright = cp_m.group(1) if cp_m else ""

    return {
        "family": name_m.group(1) if name_m else "",
        "raw_license": lic_m.group(1) if lic_m else "",
        "category": cat_m.group(1) if cat_m else "",
        "repository_url": repo_m.group(1) if repo_m else "",
        "filename": chosen_filename,
        "copyright": chosen_copyright,
    }


def _validate_pillow_render(ttf_bytes: bytes) -> bool:
    """Ensure Pillow loads the font at 32px and actually draws visible ink."""
    font = ImageFont.truetype(io.BytesIO(ttf_bytes), 32)
    img = Image.new("L", (256, 64), 255)
    draw = ImageDraw.Draw(img)
    draw.text((8, 10), "AaBbCc 123", font=font, fill=0)
    # Inverted check: bounding box of non-white pixels must be non-empty
    inv = img.point(lambda p: 255 - p)
    return inv.getbbox() is not None


def _compute_coverage(codepoints: Set[int]) -> Dict[str, Any]:
    chars = {chr(cp) for cp in codepoints if 0 <= cp <= 0x10FFFF}
    has_lower = ASCII_LOWER.issubset(chars)
    has_upper = ASCII_UPPER.issubset(chars)
    has_digits = ASCII_DIGITS.issubset(chars)
    has_basic_punct = ASCII_PUNCT.issubset(chars)

    lang_coverage: Dict[str, Dict[str, Any]] = {}
    for lang, sample in LANG_CHARS.items():
        total = len(sample)
        missing = [c for c in sample if c not in chars]
        covered = total - len(missing)
        lang_coverage[lang] = {
            "covered": covered,
            "total": total,
            "ratio": round(covered / total, 4),
            "full": covered == total,
            "missing": missing,
        }

    symbol_coverage: Dict[str, bool] = {sym: (sym in chars) for sym in SYMBOL_CHARS}
    return {
        "has_lower": has_lower,
        "has_upper": has_upper,
        "has_digits": has_digits,
        "has_basic_punct": has_basic_punct,
        "lang_coverage": lang_coverage,
        "symbol_coverage": symbol_coverage,
        "cmap_count": len(codepoints),
    }


def _fetch_and_validate_candidate(
    cand: FontCandidate,
    min_bytes: int,
    max_bytes: int,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[bytes], str]:
    """Fetch METADATA.pb + TTF for one candidate and validate license/size/PIL/cmap."""
    meta: Optional[Dict[str, Any]] = None
    lic_dir_used: Optional[str] = None
    for lic_dir in ("ofl", "apache"):
        meta_url = f"{RAW_BASE}/{lic_dir}/{cand.slug}/METADATA.pb"
        try:
            pb_bytes = _fetch_bytes(meta_url, timeout=10.0)
            meta = _parse_metadata_pb(pb_bytes.decode("utf-8"))
            lic_dir_used = lic_dir
            break
        except (urllib.error.URLError, TimeoutError):
            continue

    if meta is None or lic_dir_used is None:
        return ("miss", None, None, f"{cand.slug}: METADATA.pb not found in ofl/ or apache/")

    raw_lic = meta["raw_license"]
    if raw_lic not in ALLOWED_LICENSES:
        return ("license", None, None, f"{cand.slug}: disallowed license {raw_lic!r}")
    license_spdx = ALLOWED_LICENSES[raw_lic]

    upstream_fn = meta["filename"]
    if not upstream_fn or not upstream_fn.lower().endswith(".ttf"):
        return ("format", None, None, f"{cand.slug}: unsupported filename {upstream_fn!r}")

    ttf_url = f"{RAW_BASE}/{lic_dir_used}/{cand.slug}/{upstream_fn}"
    try:
        ttf_bytes = _fetch_bytes(ttf_url, timeout=20.0)
    except (urllib.error.URLError, TimeoutError) as exc:
        return ("download_err", None, None, f"{cand.slug}: {exc}")

    size_bytes = len(ttf_bytes)
    if size_bytes < min_bytes:
        return ("too_small", None, None, f"{cand.slug}: {size_bytes} B < {min_bytes} B")
    if size_bytes > max_bytes:
        return ("too_large", None, None, f"{cand.slug}: {size_bytes} B > {max_bytes} B")

    try:
        if not _validate_pillow_render(ttf_bytes):
            return ("blank_render", None, None, f"{cand.slug}: Pillow rendered empty glyph box")
        codepoints = extract_cmap_codepoints(ttf_bytes)
    except Exception as exc:
        return ("corrupt_ttf", None, None, f"{cand.slug}: invalid TTF ({exc})")

    cov = _compute_coverage(codepoints)
    if not (cov["has_lower"] and cov["has_upper"] and cov["has_digits"]):
        return ("non_latin", None, None, f"{cand.slug}: incomplete ASCII letters/digits")

    sha256 = hashlib.sha256(ttf_bytes).hexdigest()
    record = {
        "filename": upstream_fn,
        "family": meta["family"] or cand.name_hint,
        "slug": cand.slug,
        "license": license_spdx,
        "tier": cand.tier,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "source_url": ttf_url,
        "repository_url": meta["repository_url"],
        "copyright": meta["copyright"],
        "has_digits": cov["has_digits"],
        "has_lower": cov["has_lower"],
        "has_upper": cov["has_upper"],
        "has_basic_punct": cov["has_basic_punct"],
        "cmap_glyph_count": cov["cmap_count"],
        "lang_coverage": cov["lang_coverage"],
        "symbol_coverage": cov["symbol_coverage"],
        "_priority": cand.priority,
    }
    return ("ok", record, ttf_bytes, "ok")


def _select_balanced_pack(
    records: List[Dict[str, Any]],
    per_tier_cap: int,
    max_total_bytes: int,
) -> List[Dict[str, Any]]:
    """Select balanced per-tier fonts maximizing diacritic coverage within byte budget."""

    def _quality_key(r: Dict[str, Any]) -> Tuple[int, int, int]:
        lc = r["lang_coverage"]
        full_et = int(lc["estonian"]["full"])
        full_west = int(lc["german"]["full"] and lc["french"]["full"] and lc["italian"]["full"])
        # Prioritize full Estonian & Western European coverage, then compact size
        return (int(full_et and full_west), full_et, -r["size_bytes"])

    by_tier: Dict[str, List[Dict[str, Any]]] = {"legible": [], "cursive": [], "scrawled": []}
    for rec in records:
        by_tier[rec["tier"]].append(rec)

    selected_by_tier: Dict[str, List[Dict[str, Any]]] = {}
    for tier in ("legible", "cursive", "scrawled"):
        ranked = sorted(by_tier[tier], key=_quality_key, reverse=True)
        selected_by_tier[tier] = ranked[:per_tier_cap]

    # If total exceeds byte budget, iteratively trim the single largest font
    # from any tier still above 36 fonts so compact fonts are preserved.
    def _total_bytes() -> int:
        return sum(r["size_bytes"] for lst in selected_by_tier.values() for r in lst)

    while _total_bytes() > max_total_bytes:
        eligible_tiers = [t for t, lst in selected_by_tier.items() if len(lst) > 36]
        if not eligible_tiers:
            break
        best_tier = max(
            eligible_tiers,
            key=lambda t: max(r["size_bytes"] for r in selected_by_tier[t]),
        )
        largest_idx = max(
            range(len(selected_by_tier[best_tier])),
            key=lambda idx: selected_by_tier[best_tier][idx]["size_bytes"],
        )
        selected_by_tier[best_tier].pop(largest_idx)

    final: List[Dict[str, Any]] = []
    for tier in ("legible", "cursive", "scrawled"):
        tier_list = sorted(selected_by_tier[tier], key=lambda r: r["filename"].lower())
        final.extend(tier_list)
    return final


def _write_licenses_md(out_dir: Path, records: List[Dict[str, Any]]) -> None:
    ofl_count = sum(1 for r in records if r["license"] == "OFL-1.1")
    apache_count = sum(1 for r in records if r["license"] == "Apache-2.0")
    lines: List[str] = [
        "# Bundled Handwritten Font Bank Licenses",
        "",
        "Every font in `fonts_ofl_handwriting/` is sourced from `github.com/google/fonts`",
        "and verified to carry a permissive open-source license:",
        "",
        f"- **SIL Open Font License 1.1 (`OFL-1.1`)**: {ofl_count} fonts — https://scripts.sil.org/OFL",
        f"- **Apache License 2.0 (`Apache-2.0`)**: {apache_count} fonts — https://www.apache.org/licenses/LICENSE-2.0",
        "",
        "No proprietary, GPL, or NonCommercial fonts are included.",
        "",
        "| Tier | Family | Filename | License | Size (KB) | Copyright |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for r in records:
        cp = (r.get("copyright") or "See upstream Google Fonts repository").replace("|", "\\|")
        lines.append(
            f"| `{r['tier']}` | {r['family']} | `{r['filename']}` | `{r['license']}` "
            f"| {r['size_bytes'] / 1024:.1f} | {cp} |"
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## License Texts",
            "",
            "### SIL Open Font License 1.1 (OFL-1.1)",
            "Permission is hereby granted, free of charge, to any person obtaining a copy of",
            "the Font Software, to use, study, copy, merge, embed, modify, redistribute, and",
            "sell modified and unmodified copies of the Font Software, subject to the conditions",
            "of the SIL Open Font License Version 1.1 (https://scripts.sil.org/OFL).",
            "",
            "### Apache License, Version 2.0 (Apache-2.0)",
            "Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use",
            "these files except in compliance with the License. You may obtain a copy of the",
            "License at https://www.apache.org/licenses/LICENSE-2.0.",
            "",
        ]
    )
    (out_dir / "FONT_LICENSES.md").write_text("\n".join(lines), encoding="utf-8")


def build_candidates() -> List[FontCandidate]:
    seen: Set[str] = set()
    out: List[FontCandidate] = []
    # Deduplicate prioritizing scrawled -> cursive -> legible if any overlap exists
    for tier in ("scrawled", "cursive", "legible"):
        for idx, name in enumerate(TIER_CANDIDATES[tier]):
            slug = name.lower()
            if slug in seen:
                continue
            seen.add(slug)
            out.append(FontCandidate(tier=tier, name_hint=name, slug=slug, priority=idx))
    return out


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and validate OFL/Apache handwriting font bank.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--min-bytes", type=int, default=5_000)
    p.add_argument("--max-bytes", type=int, default=400_000)
    p.add_argument("--per-tier-cap", type=int, default=42)
    p.add_argument("--max-total-mb", type=float, default=11.8)
    p.add_argument("--workers", type=int, default=24)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_candidates()
    print(f"Probing and validating {len(candidates)} font candidates with {args.workers} threads...")

    validated: List[Dict[str, Any]] = []
    ttf_blobs: Dict[str, bytes] = {}
    skip_reasons: Dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_fetch_and_validate_candidate, c, args.min_bytes, args.max_bytes): c
            for c in candidates
        }
        for fut in as_completed(futures):
            status, rec, blob, msg = fut.result()
            if status == "ok" and rec is not None and blob is not None:
                validated.append(rec)
                ttf_blobs[rec["filename"]] = blob
            else:
                skip_reasons[status] = skip_reasons.get(status, 0) + 1
                print(f"  [skip:{status}] {msg}")

    selected = _select_balanced_pack(
        validated,
        per_tier_cap=args.per_tier_cap,
        max_total_bytes=int(args.max_total_mb * 1_000_000),
    )

    selected_filenames = {r["filename"] for r in selected}
    # Remove stale .ttf files in out_dir not in selected set
    for existing in out_dir.glob("*.ttf"):
        if existing.name not in selected_filenames:
            existing.unlink()

    for rec in selected:
        rec.pop("_priority", None)
        fn = rec["filename"]
        (out_dir / fn).write_bytes(ttf_blobs[fn])

    total_bytes = sum(r["size_bytes"] for r in selected)
    tier_counts = {
        t: sum(1 for r in selected if r["tier"] == t)
        for t in ("legible", "cursive", "scrawled")
    }
    lang_full_counts = {
        lang: sum(1 for r in selected if r["lang_coverage"][lang]["full"])
        for lang in LANG_CHARS
    }
    symbol_counts = {
        sym: sum(1 for r in selected if r["symbol_coverage"][sym])
        for sym in SYMBOL_CHARS
    }

    manifest = {
        "schema_version": "1.0",
        "total_fonts": len(selected),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "tier_counts": tier_counts,
        "license_counts": {
            "OFL-1.1": sum(1 for r in selected if r["license"] == "OFL-1.1"),
            "Apache-2.0": sum(1 for r in selected if r["license"] == "Apache-2.0"),
        },
        "full_language_coverage_counts": lang_full_counts,
        "symbol_coverage_counts": symbol_counts,
        "fonts": selected,
    }
    (out_dir / "FONT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_licenses_md(out_dir, selected)

    print(
        f"\nSaved {len(selected)} fonts ({total_bytes / (1024 * 1024):.2f} MiB / "
        f"{total_bytes / 1_000_000:.2f} MB) to {out_dir}"
    )
    print(f"Tiers: {tier_counts}")
    print(f"Licenses: {manifest['license_counts']}")
    print(f"Full language coverage: {lang_full_counts}")
    print(f"Symbol coverage: {symbol_counts}")
    if skip_reasons:
        print(f"Skipped counts: {skip_reasons}")

    if len(selected) < 110:
        print(f"ERROR: Only {len(selected)} fonts validated (< 110 required)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
