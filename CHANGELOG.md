# Changelog

All notable changes to `hw-score-sim` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased] — 2026-12-05

### Added

- **Group 1D autograph macro-topologies (`macro_topologies.py`, `scripts/build_group1d_batch.py`):**
  - `render_score_handwritten(..., group1d_topology="auto"|"debussy_rastrum"|"quartet_zero_gap"|"mozart_deleted_bar")`, CLI `--group1d`; page parameters are sampled from the declared `DECLARED_DISTRIBUTIONS` (RNG keyed only on `(seed, "group1d")`) and echoed in the GT JSON (`group1d`, `group1d_realised`).
  - Intra-system unused rastrum staves (`intra_system_blank_count`, `prerule_keep_tacet_staves`, widened `inter_system_blank_count_max`): emitted as `is_blank_prerule` single-staff layouts with `intra_system_blank_of`; zero GT tokens.
  - Zero-gap pre-ruled quartet paper (`zero_inter_system_gap` + `dense_fill_blank_staves`) with faint pre-printed braces (`faint_prerule_brace_blend`, also over unused groups).
  - Mid-system deleted bars (`deleted_bar_count`): a scribe false-start copy of the following bar is rendered and crossed out full height; GT stays the original score (`gt_measure_start/end` per system; per-system export maps back to GT ranges).
  - `return_ink_occupancy_mask` / `--ink-occupancy-mask`: exact pre-substrate binary ink support (`<out>.ink_occupancy.png`, alpha > 0, excludes stains/wear/marks).

- **Full `VARIANCE.md v4` Compliance (`dc2b776` + `461f8b5`):**
  - **Guitar TAB & Chord Diagrams:** 6-line guitar TAB staves (`T-4`/`T-5`/`T-6` TAB clef), handwritten fret numerals, HOPO arcs, bend arrows, and `<harmony><frame>` guitar chord boxes.
  - **Orchestral & Multi-Part Scale:** Increased `max_parts=24`, added `hideEmptyStaves` cutaway support and `part_indices` tracking, plus 1/2/4-bar measure repeats, cue notes, and pedal markings.
  - **Extended Noteheads & Modern Media:** Added `nh-slash`, `nh-diamond`, `nh-triangle`, and `nh-square` noteheads; activated `modern_tablet_stylus` preset with pre-ink stylus guard.
  - **Strict Ground-Truth Hygiene & Metadata:** Default `allow_non_gt_text=False` (zero stealth text leakage), `scratch_out_prob <= 0.06` cap, 12-key `hw_meta` + post-resolution `style_metadata` emission, and T1–T6 instrumentation tier inference.
  - **Multilingual OFL Text Permutation:** Sorted, script-safe permutation across bundled SIL OFL-1.1 fonts (zero-tofu Latin, Cyrillic, Greek, CJK, Hebrew, and Arabic).
- **Packaging, Typing & CLI Ergonomics:**
  - Added PEP 561 `py.typed` marker, `python -m hw_score_sim` (`__main__.py`), and `--version` CLI flag.
  - Switched CI and release workflows to `pytest -q` (`409 passed, 0 failed`).
  - Documented accurate MIT code + bundled SIL OFL-1.1 text fonts licensing.
- **Public Hugging Face Showcase Dataset:**
  - Linked [`gregoreesmaa/synthetic-handwritten-music-5k`](https://huggingface.co/datasets/gregoreesmaa/synthetic-handwritten-music-5k) (`5,000` paired `image` + `bekern` handwritten pages generated with `hw-score-sim` + `doc-photo-degrade`).

### Changed & Fixed

- **Visual Realism & Layout (`461f8b5`):**
  - Optical-density multiply ink compositing and RNG-salted ink pooling on `StrokeCanvas`.
  - Stochastic barline gaps, pencil striation, and foxing variation; smooth C¹ `advance_ink_dip` modulation.
  - Staggered chord accidental columns to prevent accidental collisions.
  - `<multiple-rest>N</multiple-rest>` trailing-bar collapse, per-staff voice normalization (`5..8` → `1..4`), and implicit tuplet auto-close in `musescore_compat.py`.
- **Performance:**
  - Streaming in-place MTF/grain processing (~50% lower peak RAM on full-page renders).
  - LRU caching on `parse_score` for repeated multi-style renders of the same score.
  - Default `non_periodic_tile=True` eliminating 256 px periodic paper-tooth tiling.

---

## [0.10.0 – 0.10.19] — 2026-11-25 to 2026-12-04

### Added & Improved

- **Archival Optical & Ink Physics:** Flatbed optical PSF/MTF softness, directional capillary ink-edge bleed, along-stroke ink-load modulation, post-PSF anisotropic paper tooth, laid-wire ribbing, warm oxidized iron-gall chroma, copy-stand illumination, organic scanner-bed framing, and full-leaf blank preruling.
- **20c–21c Modern Presets (`modern_presets.py`):** Dedicated contemporary pen/pencil/marker/stationery/spiral/tablet presets, `--era` and `--modern-era-ratio` CLI controls, and 55% 20c–21c era-balanced synthesis.
- **Percussion & Extended Notation:** Percussion clefs, 1–4 line staves, C-1 clef, non-text rehearsal marks, figured bass, harmony degrees, visual-to-MusicXML parity fixes, and 14-field canonical ML export (`to_canonical_row`).
- **Bundled Multilingual SIL OFL-1.1 Fonts (`fonts_ofl/`, `unicode_text.py`):** Script-aware Non-Latin Unicode handwriting support (Cyrillic, Greek, CJK, Hebrew, Arabic) with zero-tofu cmap verification and NFC normalization.
- **Realism Calibration & Benchmarks (`realism_bench.py`, `realism_bench_t2.py`):** Multi-round calibration of handwritten lyrics/text, glyph/rest morphology, modern preset optics/warmth, and verso bleed bounds.

---

## [0.3.0] — 2026-11-24

### Added

- **Hyper-Diversity Engine Across 4 Orthogonal Layers (100% Backward-Compatible):**
  - **Layer 1 — Macro Layout, Rastrum Ruling & Physical Substrates (`renderer.py`, `stroke_engine.py`, `layout_quirks.py`):**
    - Wired `draw_rastrum_staff` with L→R ink fade (`staff_lr_fade`), 5 per-line weight profiles (`staff_line_weight_profile`), line-end stagger, dry-nib skips, and double-pull rastrum splices.
    - Added macro page-layout modes (first-system indent, asymmetric recto/verso margins, ragged-right autograph jitter, page skew drift, variable `sp` scale & vertical rhythm, cross-staff barlines / mensurstrich, and 6 page-furniture modes for titles, folios, and headers).
    - Upgraded `make_manuscript_paper` with physical paper borders, 3-hole / 2-hole punches, wire spiral coils, book-gutter shadows, yellow legal pads, engineering 5 mm grids, Ozalid cyan streaks, and laid chainlines.
  - **Layer 2 — 86 Secondary & Expressive Glyph Archetypes (`src/hw_score_sim/expressive_glyphs.py`):**
    - 13 new registries covering slurs/ties (10), time signatures (10, activating `C` and cut-time `¢`), dynamics (8), hairpins (8), articulations & ornaments (8, incl. Keil wedges, `tr~~~`, Baroque `+`, mordents, tent/horseshoe/flat fermatas), augmentation dots (6), tuplets (6), grace slashes (5), arpeggios (5), courtesy brackets (5), braces (5), voltas (5), and multi-bar rests (5), plus deterministic `resolve_expressive_archetypes(style)`.
  - **Layer 3 — Living Manuscript Overlays, Corrections & Wear (`src/hw_score_sim/manuscript_marks.py`):**
    - `SafeZoneGuard` guaranteeing 100% OMR ground-truth safety (zero overlap with active notation bboxes; bounded translucent washes and smears).
    - 8 multi-tool `ANNOTATION_PERSONAS` (red/blue conductor grease-pencil eyeglasses & rehearsal boxes, string bowings, piano `Ped.`/`*`, jazz RealBook section headers, choral breath marks, archival librarian rubber stamps, film-studio highlighter/timecodes, composer working drafts), 7 strictly off-GT `CANCELLATION_STYLES`, 4 handwritten chord-symbol vocabularies, 5 measure-number styles, left/right palm-drag smears, capillary ink blots, quill-test scribbles, caret callouts, structured mirrored verso notation bleed-through, fold creases, foxing clusters, and dog-ear/thumb wear — all logged to `gt_payload["manuscript_marks"]`.
  - **Layer 4 — Spacing Habits, 4 Cursive Ligatures & Micro-Motor Ductus (`styles.py`, `layout_quirks.py`, `glyph_variants.py`, `renderer.py`):**
    - 7 named `SPACING_DUCTUS_PROFILES` + `resolve_ductus_param`, duration-power rhythmic spacing (`duration_spacing_gamma`), piecewise late-bar panic cram, polyphonic cross-voice slop, duration-dependent notehead sizing, 4 cursive pen-lift ligatures (`draw_cursive_ligature`), phrase-arc & downbeat pressure modulation, stem/beam overshoot & air-gap physics, and hard-clamped `<= ±0.17 sp` OMR-safe pitch-slop.
  - **234-Style Auto-Diversification Resolver (`src/hw_score_sim/profile_resolver.py`):**
    - `resolve_page_and_expressive_profile(style)` automatically equips all 234 existing styles (including all 75 Hero Scribes) with era- and medium-coherent Layers 1–4 diversity while always honoring explicit overrides.
- **8-Style Visual Showcase in `README.md` (`docs/images/showcase_01..08_*.jpg`):**
  - Side-by-side 8-scribe showcase rendering the exact same MusicXML excerpt across 8 centuries, 6 paper stocks, 8 notehead archetypes, and 5 legibility tiers (`< 1.2 MB` total).

---

## [0.2.0] — 2026-11-24

### Added

- **75 Flagship Hero Scribes (`src/hw_score_sim/style_packs/hero_scribes.json`):**
  - Expanded the registered style catalog from **159 → 234** styles across 11 curated JSON packs + 20 built-in core profiles (building on the initial 25 Wave-1 heroes with +50 Wave-2 heroes).
  - Spans nine centuries and 10 major paleographic traditions:
    - *Medieval & Renaissance (6):* Hildegard of Bingen, Josquin des Prez, Palestrina, William Byrd, Tomás Luis de Victoria, Carlo Gesualdo.
    - *Baroque Court & Virtuosi (9):* Monteverdi, Barbara Strozzi, Buxtehude, Purcell, Couperin, Vivaldi, Rameau, Domenico Scarlatti, Anna Magdalena Bach.
    - *Classical & Galant (5):* C.P.E. Bach, Gluck, Haydn, Boccherini, Chevalier de Saint-Georges.
    - *Romantic Fair Copies, Opera & Virtuosi (10):* Paganini, Rossini, Berlioz, Fanny Hensel, Mendelssohn, Clara Schumann, Tchaikovsky, Dvořák, Grieg, Elgar.
    - *Late-Romantic, Impressionist, Iberian, Nordic & Slavic (10):* Mussorgsky, Janáček, Mahler, Albéniz, Sibelius, Scriabin, Rachmaninoff, Ravel, Prokofiev, Lili Boulanger.
    - *Second Viennese, Modernist & Avant-Garde (8):* Schoenberg, Webern, Berg, Stravinsky, Messiaen, Boulez, Xenakis, George Crumb.
    - *American Concert & Broadway (5):* Charles Ives, George Gershwin, Aaron Copland, Leonard Bernstein, Stephen Sondheim.
    - *Jazz, Big Band & Tango (9):* Ellington/Strayhorn, Gil Evans, Thelonious Monk, Astor Piazzolla, Charles Mingus, Miles Davis, John Coltrane, Bill Evans, Blue Note Van Gelder Ozalid.
    - *Film, Game & Anime (7):* Erich Wolfgang Korngold, Bernard Herrmann, Ennio Morricone, John Williams, Joe Hisaishi, Ryuichi Sakamoto, Nobuo Uematsu.
    - *Global Folk, Studio Session & Contemporary (6):* Flamenco Jerez, Odessa Klezmer, County Clare Irish Trad, Rio Choro, Abbey Road Strings, Songwriter Spiral Gel-Pen.
  - Every single one of the 75 hero profiles passes strict `validate_style()` with zero warnings/clamps, maps cleanly across all 4 canonical axes in `catalog.py`, and clears `test_pairwise_style_diversity` (`min dist > 1.0` across all 234 styles).

---

## [0.1.0] — 2026-11-24

Initial public MIT-licensed release of `hw-score-sim`, a pure-Python procedural handwritten sheet-music rendering engine for MusicXML and MuseScore files.

### Added

- **Symbolic Notation Parser & Exporter (`musescore_compat.py`):**
  - Native parsing for MusicXML 3.1/4.0 (`.musicxml`, `.mxl`) and MuseScore 3/4 (`.mscx`, `.mscz`) with zero external binaries.
  - Full notation coverage: multi-voice polyphony (voices 1–4), opposing stems and collision nudges, ties & slurs (intra- and cross-measure), tuplets, articulations, ornaments, grace notes, dynamics, hairpins, tempo markings, lyrics, mid-measure clef/key/time changes, `8va`/`8vb` clefs, double and courtesy accidentals, multi-bar rests, and volta repeat brackets.
  - `export_score_to_musicxml()` helper for per-system ground-truth targets.
- **159 Handwritten Scribe Styles Across 10 JSON Packs (`styles.py`, `style_packs/*.json`):**
  - 20 built-in core scribe profiles plus 139 styles across 10 auto-discovered JSON packs spanning Renaissance/Baroque quills, Romantic autographs, 20th-century modernist/film-studio hands, 1970s Real Book & jazz copyists, and extreme/degraded everyday pens and pencils.
  - Declarative `"extends"` multi-level JSON inheritance with cycle detection and strict parameter validation.
  - Continuous style interpolation (`interpolate_styles`) and unbounded unseen-scribe generation (`sample_random_scribe`).
- **134 Discrete Glyph Archetypes + 5 Ledger Styles (`glyph_variants.py`, `structural_glyphs.py`):**
  - 18 noteheads (including ultra-slim `needle_slash`, `hairline_dash`, `pinprick_dot`, `vertical_tick`, `slim_oval`, `slim_diamond`), 18 stems, 20 flags, 14 beams, 18 clefs, 18 key-signature/accidental styles, 18 barlines, 10 rests, and 5 ledger-line styles.
- **Calligraphic Stroke & Paper Physics (`stroke_engine.py`, `layout_quirks.py`):**
  - Pure NumPy/Pillow `StrokeCanvas` with broad/pointed nib-angle width modulation, pressure taper, ink pooling, dry-brush dropout, split-nib effects, smooth bow wobble, neuromuscular tremor, and tileable paper-tooth texture.
  - 6 procedural paper stocks (`aged_rag`, `bright_white`, `cream_manuscript`, `spiral_notebook`, `ozalid_blue`, `soviet_green_tint`) with laid-paper grain, foxing/mottling, reverse-side bleed-through, eraser smudges, curved rastrum staves, and end-of-bar cramming.
- **Ground-Truth & ML Dataset Ergonomics (`renderer.py`, Python API):**
  - Schema v1.0 companion JSON ground truth with Bezier staff curves, system/measure bounds, and symbol annotations.
  - Ergonomic Python & OMR dataset helpers (`render_sample`, `ScribeSampler`, `filter_styles`, `to_coco_annotations`, `to_yolo_labels`) plus optional cropped per-system PNG + MusicXML export.
- **Command-Line Interfaces (`cli.py`):**
  - `hw-score-sim` for single/batch rendering, `--list-styles`, and `--export-train-dir`.
  - `hw-score-gallery` for parallel HTML visual galleries (`scores`, `stems-flags`, and `structural` modes).
- **Documentation & Examples:**
  - Comprehensive `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and runnable examples (`examples/01_time_machine_strip.py` through `examples/04_custom_scribe_from_json.py`).
