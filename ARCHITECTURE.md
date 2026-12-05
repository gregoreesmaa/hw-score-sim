# Architecture — `hw-score-sim`

`hw-score-sim` is a pure-Python (`numpy` + `pillow`) procedural rendering engine that transforms symbolic music notation (`.musicxml`, `.mxl`, `.mscx`, `.mscz`) into photorealistic handwritten manuscripts paired with exact pixel-level ground truth.

Zero external engraving binaries (no MuseScore, no LilyPond, no Verovio, no Ghostscript) and zero scanned proprietary/NC font assets are used anywhere in the pipeline. Compact **SIL OFL-1.1** fonts in `src/hw_score_sim/fonts_ofl/` are bundled solely for zero-tofu multilingual text (lyrics, tempo, dynamics, rehearsal marks).

---

## End-to-End Pipeline

```mermaid
flowchart LR
    A["Input Score (.musicxml / .mxl / .mscx / .mscz)"] --> B["Score IR + LRU Cache (musescore_compat.py)"]
    B --> C["Page, Layout Quirks & Profile Resolver (renderer.py + layout_quirks.py + profile_resolver.py)"]
    S["Style Registry, 11 JSON Packs & Modern Presets (styles.py + style_packs/*.json + modern_presets.py)"] --> C
    S --> D
    S --> E
    C --> D["Procedural Stroke Engine + 250 Glyph Archetypes (stroke_engine.py + glyph_variants.py + structural_glyphs.py + rest_variants.py + expressive_glyphs.py)"]
    D --> E["Optical-Density Ink, Streaming MTF/Grain & Paper Physics (StrokeCanvas + make_manuscript_paper)"]
    E --> F["Rendered Manuscript PNG"]
    C --> G["Schema v1.0 GT + 12-Key hw_meta (Bezier Staves, BBoxes, COCO, YOLO, Canonical Row, MusicXML)"]
    D --> G
```

---

## Module Map

| Module (`src/hw_score_sim/`) | Responsibility |
|---|---|
| `musescore_compat.py` | **Parser & Score IR.** Parses MusicXML 3.1/4.0 (`.musicxml`, `.mxl`) and MuseScore 3/4 (`.mscx`, `.mscz`) with `parse_score` LRU caching into typed dataclasses (`ParsedScore`, `PartData`, `MeasureData`, `NoteEvent`, `RestEvent`, `HarmonyEvent`, `RehearsalEvent`, `FiguredBassEvent`, `TieSlurSpan`, `HairpinSpan`, `DynamicEvent`, `TempoEvent`, `VoltaBracket`). Supports up to `max_parts=24`, `hideEmptyStaves` cutaway + `part_indices`, 6-line guitar TAB + fret/HOPO/bends, `<harmony><frame>` chord boxes, percussion 1–4 line staves, `<multiple-rest>N</multiple-rest>` trailing-bar collapse, per-staff voice normalization (`5..8` → `1..4`), implicit tuplet auto-close, and MusicXML export. |
| `styles.py` + `style_packs/*.json` | **Scribe Style Registry.** Holds 20 built-in core styles and auto-discovers 214 additional styles across 11 JSON packs (234 total, including 75 flagship `hero_*` scribes). Supports multi-level `"extends"` inheritance with cycle detection, strict `REQUIRED_STYLE_KEYS` and numeric-bound validation, continuous style interpolation (`interpolate_styles`), and unbounded unseen-scribe generation (`sample_random_scribe`). |
| `modern_presets.py` | **20c–21c Contemporary Media Presets.** Defines modern stationery, spiral pads, gel/ballpoint/felt-tip/pencil media, and `modern_tablet_stylus` (with pre-ink stylus guard). |
| `profile_resolver.py` | **Auto-Diversification & Archival Geometry Resolver.** Deterministically resolves Layers 1–4 page/expressive/archival profiles for all 234 styles while honoring explicit overrides and preserving `book_gutter_shadow` and `scratch_out_prob <= 0.06`. |
| `layout_quirks.py` | **Paper Synthesis & Human Geometry.** Generates multi-scale procedural manuscript paper (`make_manuscript_paper` across 6 `PAPER_TYPES`: laid-paper grain, foxing/mottling, edge aging, reverse-side bleed-through, eraser smudges, stains, spiral coils, punches). Computes curved rastrum staff splines, organic slope drift, non-uniform bar widths, end-of-bar cramming, and horizontal rhythmic spacing jitter. |
| `stroke_engine.py` | **Calligraphic Vector-Stroke Rasterizer.** Provides `StrokeCanvas` (float32 RGB canvas in `[0, 1]` with optical-density multiply ink compositing, default `non_periodic_tile=True` paper-tooth grain, streaming in-place MTF/grain for ~50% lower peak RAM, RNG-salted ink pooling, smooth C¹ `advance_ink_dip`, stochastic pencil striation, and dry-brush dropout) and core primitives (`draw_calligraphic_polyline`, `draw_filled_blob`, `draw_staff_line`, `draw_rastrum_staff`). |
| `glyph_variants.py` | **Musical Glyph Archetypes.** Procedural vector generators for 18 notehead archetypes (plus `nh-slash`, `nh-diamond`, `nh-triangle`, `nh-square`), 18 stem archetypes, 20 flag archetypes, 14 beam archetypes, 10 legacy rest archetypes, 5 ledger-line styles, staggered chord accidental columns, guitar fret numerals / HOPO arcs / bend arrows / chord frames, plus dots, ties, slurs, articulations, and dynamics. |
| `structural_glyphs.py` | **Structural Glyph Archetypes.** Self-contained registry of 54 structural variants: 18 clef archetypes (G, F, C, G8vb, G8va, percussion, TAB `T-4`/`T-5`/`T-6`), 18 key-signature & accidental archetypes, and 18 barline archetypes (with stochastic barline gaps and 1/2/4-bar measure repeats). |
| `rest_variants.py` | **Extended Pause/Rest Archetypes.** 30 standalone rest archetypes (18 quarter + 6 flagged + 6 bar/fermata rests) disjoint from legacy `REST_ARCHETYPES`. |
| `expressive_glyphs.py` | **Secondary & Expressive Archetypes.** 86 expressive glyph archetypes across 13 registries (slurs, time signatures incl. `C`/`¢`, dynamics, hairpins, articulations, dots, tuplets, grace slashes, arpeggios, courtesy brackets, braces, voltas, multi-bar rests). |
| `manuscript_marks.py` | **OMR-Safe Living-Manuscript Overlays.** `SafeZoneGuard`, 8 annotation personas, 7 off-GT cancellation styles (`scratch_out_prob <= 0.06`), `allow_non_gt_text=False` guard, chord symbols, measure numbers, palm smears, blots, verso bleed, fold creases, and foxing clusters. |
| `unicode_text.py` + `fonts_ofl/` | **Zero-Tofu Multilingual Text Engine.** Script-aware NFC text rendering across Latin, Cyrillic, Greek, CJK, Hebrew, and Arabic using sorted, script-safe permutation over bundled SIL OFL-1.1 fonts. |
| `renderer.py` | **Page Orchestrator & Ground-Truth Emitter.** Runs `layout_score_pages` and `render_score_handwritten` (`render_score`): synthesizes paper, rules curved staves (incl. 1–4 line percussion & 6-line TAB), resolves beams/stems/slurs/hairpins/lyrics/staggered accidentals, composites strokes onto `StrokeCanvas`, emits PNG + Schema v1.0 GT JSON (with post-resolution `style_metadata`), and optionally exports cropped per-system strips with exact MusicXML targets. |
| `sampler.py` + `catalog.py` | **Curriculum Sampler & Faceted Index.** Stateless 64-bit BLAKE2b `derive_seed`, `ScribeSampler`, 4-axis paleographic catalog (`era`, `medium`, `implement`, `legibility`). |
| `ml_export.py` | **ML Dataset Exporters.** `render_sample`, `to_coco_annotations`, `to_yolo_labels`, `to_canonical_row` (12-key `VARIANCE.md v4` `hw_meta` + T1–T6 instrumentation tiers), `HandwrittenScoreDataset`, and `to_hf_generator`. |
| `cli.py` + `__main__.py` | **CLI Entrypoints.** Implements `hw-score-sim` (`--version`, `--era`, `--modern-era-ratio`, `--list-styles`, `--export-train-dir`), `python -m hw_score_sim`, and `hw-score-gallery`. |
| `py.typed` | **PEP 561 Typing Marker.** Marks the package as typed for static type checkers (`mypy`, `pyright`). |

---

## Determinism & Reproducibility Contract

Every visual and geometric decision in `hw-score-sim` is driven by caller-supplied seeds:

- **Zero hidden global RNG state:** Paper grain, rastrum curvature, bar width variance, glyph wobble, tremor, dropout, rest-archetype draws, and marginalia all draw from explicit `numpy.random.Generator` and `random.Random` instances seeded from `seed`.
- **Bit-identical re-renders:** Calling `render_score(score_path, style_name, out_png, seed=42)` twice with the same inputs produces identical pixel arrays and identical Ground-Truth JSON.
- **Parallel safety:** Batch jobs (such as `hw-score-gallery` using `ProcessPoolExecutor`) assign an independent `seed + idx` per item so output never depends on worker scheduling order.

---

## Ground-Truth Schema v1.0

Each rendered page produces a companion `.json` sidecar (and in-memory payload) containing:

- **Page metadata:** `score_title`, `source_path`, `style`, `seed`, `page_w`, `page_h`, post-resolution `style_metadata`, and 12-key `VARIANCE.md v4` `hw_meta` (via `to_canonical_row`).
- **System & staff geometry (`systems`):**
  - System measure range (`measure_start`, `measure_end`), `part_indices` (for `hideEmptyStaves` cutaway), and horizontal bounds.
  - Per-staff geometry (1–4 line percussion, 5-line standard, 6-line guitar TAB): `part_index`, `part_name`, `sp` (staff space in pixels), `y_center`, and Bezier/spline control points (`ctrl_pts`) tracking exact rastrum curvature across the page.
  - Symbol-level bounding boxes and semantic labels for downstream object detection and sequence OMR.
- **ML Dataset Exporters:**
  - `to_coco_annotations(...)` converts rendered samples into standard MS-COCO detection dictionaries (`images`, `annotations`, `categories`).
  - `to_yolo_labels(...)` emits normalized `(class_id, cx, cy, w, h)` label lines.
  - `to_canonical_row(...)` emits canonical training metadata rows with 12-key `hw_meta` and T1–T6 instrumentation tier labels.
  - `--export-train-dir` crops per-system strips and pairs each strip with an exact MusicXML slice (`export_score_to_musicxml`) for sequence-to-sequence / `bekern` training.

---

## Key Design Decisions

1. **Optical-density multiply ink compositing & streaming MTF/grain on `StrokeCanvas`:** Ink strokes blend via optical-density multiplication against non-periodic paper-tooth textures with RNG-salted pooling and streaming in-place MTF/grain (~50% lower peak RAM), yielding realistic graphite striation, iron-gall pooling, and marker overlap.
2. **Data-driven style packs with `"extends"`:** Keeping 214 scribe profiles in declarative JSON across 11 packs under `style_packs/` allows musicologists and ML practitioners to contribute new hands without touching Python code while enforcing strict validation on load.
3. **Permissive licensing by construction:** All engine code and procedural paleographic styles are **MIT-licensed**, and bundled multilingual text fonts in `fonts_ofl/` are **SIL OFL-1.1** — free of `CC-BY-NC` or `GPL` restrictions for both open-weights and commercial OMR training.
