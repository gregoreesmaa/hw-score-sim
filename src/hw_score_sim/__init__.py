"""Procedural handwritten sheet-music rendering engine (`hw-score-sim`)."""

from __future__ import annotations

from .expressive_glyphs import (
    ARPEGGIO_ARCHETYPES,
    ARTICULATION_ARCHETYPES,
    BRACE_ARCHETYPES,
    COURTESY_ARCHETYPES,
    DOT_ARCHETYPES,
    DYNAMIC_ARCHETYPES,
    EXPRESSIVE_REGISTRIES,
    GRACE_SLASH_ARCHETYPES,
    HAIRPIN_ARCHETYPES,
    MULTIBAR_ARCHETYPES,
    SLUR_ARCHETYPES,
    TIMESIG_ARCHETYPES,
    TUPLET_ARCHETYPES,
    VOLTA_ARCHETYPES,
    resolve_expressive_archetypes,
)
from .manuscript_marks import (
    ANNOTATION_PERSONAS,
    CANCELLATION_STYLES,
    CHORD_SYMBOL_STYLES,
    MEASURE_NUMBER_STYLES,
    PALM_SMEAR_HANDS,
    SafeZoneGuard,
)
from .ml_export import (
    CANONICAL_ROW_FIELDS,
    HandwrittenScoreDataset,
    RenderSample,
    export_dataset_sample,
    infer_instrumentation_tier,
    normalize_canonical_era,
    render_sample,
    to_canonical_row,
    to_coco_annotations,
    to_hf_generator,
    to_yolo_labels,
)
from .mung_conditional_sampler import (
    BiomechanicalMotorSampler,
    EmpiricalMungConditionalSampler,
    build_bspline_staff_evaluator,
    build_bspline_staff_y,
    clamp_monotonic_note_xs,
    normalize_scribe_era,
)
from .musescore_compat import (
    FiguredBassEvent,
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RehearsalEvent,
    RestEvent,
    export_score_to_musicxml,
    inject_v47_measure_repeats,
    parse_score,
)
from .renderer import (
    StaffLayout,
    SystemLayout,
    layout_score_pages,
    render_score,
    render_score_handwritten,
)
from .rest_variants import (
    ALL_NEW_PAUSE_ARCHETYPES,
    BAR_REST_ARCHETYPES,
    FLAGGED_REST_ARCHETYPES,
    NEW_QUARTER_REST_ARCHETYPES,
    draw_pause_variant,
)
from .modern_presets import (
    JAZZ_LEADSHEET_PRESET,
    get_jazz_leadsheet_preset,
    render_jazz_leadsheet_score,
)
from .scorestroke_vectors import (
    ScoreStrokeBank,
    ScoreStrokeTemplate,
    is_scorestroke_available,
    load_scorestroke_bank,
)
from .structural_glyphs import (
    BARLINE_ARCHETYPES,
    CLEF_ARCHETYPES,
    KEYSIG_ARCHETYPES,
)
from .catalog import (
    ERA_PRESETS,
    HISTORICAL_ERAS,
    HISTORICAL_FORBIDDEN_MEDIA,
    HISTORICAL_IMPLEMENTS,
    list_historical_styles,
)
from .profile_resolver import (
    ALL_ARCHIVAL_LAYOUT_PROFILES,
    ARCHIVAL_LAYOUT_PROFILES,
    ARCHIVAL_V08_PRESETS,
    COMPACT_ARCHIVAL_LAYOUT_PROFILES,
    DENSE_ARCHIVAL_LAYOUT_PROFILES,
    HAIRLINE_INK_MODES,
    LARGE_ARCHIVAL_LAYOUT_PROFILES,
    SCANNER_BORDER_MODES,
    SEPIA_MODES,
    apply_archival_border_and_staves_profile,
    apply_dense_archival_profile,
    apply_dense_landscape_profile,
    apply_hairline_ink_profile,
    apply_historical_era_profile,
    apply_scan_ink_profile,
    apply_sepia_archival_profile,
    get_19c_sepia_quartet_preset,
    get_archival_v08_preset,
    list_archival_v08_presets,
    resolve_page_and_expressive_profile,
    sample_archival_page_geometry,
    sanitize_historical_clean_style,
)
from .real_hw_calibration import (
    DEFAULT_RAW_ANCHOR_PROB,
    ENV_CALIBRATED_PRESET,
    ENV_REAL_PAPER_BANK,
    MIN_RAW_ANCHOR_PROB,
    VARIANCE_RATIO_BOUNDS,
    composite_ink_onto_paper_beer_lambert,
    load_calibrated_preset,
    load_real_paper_bank,
    normalize_calibration_era,
    sample_calibrated_style_overrides,
    sample_real_paper_patch,
    tile_paper_patch_non_periodic,
)
from .styles import (
    BEAM_ARCHETYPES,
    BEAM_GROUPING_MODES,
    BEAM_SLOPE_STYLES,
    FLAG_ARCHETYPES,
    L3_SCRIPT_STYLES,
    LEDGER_STYLES,
    LIGATURE_PATTERNS,
    MODERN_PAD_GRIDS,
    NOTEHEAD_ARCHETYPES,
    PAPER_TYPES,
    REST_ARCHETYPES,
    SCRIBE_STYLES,
    SPACING_DUCTUS_PROFILES,
    STEM_ARCHETYPES,
    get_style,
    interpolate_styles,
    is_18c_19c_historical_era,
    list_styles,
    register_style,
    reload_style_packs,
    resolve_ductus_param,
    resolve_keysig_hard_negative_prob,
    sample_random_scribe,
)

__version__ = "0.10.19"

__all__ = [
    "__version__",
    # Primary rendering & parsing facade
    "render_score",
    "render_score_handwritten",
    "parse_score",
    "layout_score_pages",
    "export_score_to_musicxml",
    "inject_v47_measure_repeats",
    "is_18c_19c_historical_era",
    "resolve_keysig_hard_negative_prob",
    # Generic ML export & in-memory rendering
    "CANONICAL_ROW_FIELDS",
    "RenderSample",
    "infer_instrumentation_tier",
    "normalize_canonical_era",
    "render_sample",
    "to_canonical_row",
    "to_coco_annotations",
    "to_yolo_labels",
    "export_dataset_sample",
    "HandwrittenScoreDataset",
    "to_hf_generator",
    # Style registry & procedural scribe sampling
    "SCRIBE_STYLES",
    "list_styles",
    "get_style",
    "register_style",
    "reload_style_packs",
    "sample_random_scribe",
    "interpolate_styles",
    # Glyph & layout archetype registries
    "NOTEHEAD_ARCHETYPES",
    "STEM_ARCHETYPES",
    "FLAG_ARCHETYPES",
    "BEAM_ARCHETYPES",
    "BEAM_SLOPE_STYLES",
    "BEAM_GROUPING_MODES",
    "CLEF_ARCHETYPES",
    "KEYSIG_ARCHETYPES",
    "BARLINE_ARCHETYPES",
    "REST_ARCHETYPES",
    "NEW_QUARTER_REST_ARCHETYPES",
    "FLAGGED_REST_ARCHETYPES",
    "BAR_REST_ARCHETYPES",
    "ALL_NEW_PAUSE_ARCHETYPES",
    "draw_pause_variant",
    "LEDGER_STYLES",
    "L3_SCRIPT_STYLES",
    "MODERN_PAD_GRIDS",
    "PAPER_TYPES",
    # v0.3.0 Expressive archetypes, living-manuscript marks, ductus & auto-resolver
    "EXPRESSIVE_REGISTRIES",
    "SLUR_ARCHETYPES",
    "TIMESIG_ARCHETYPES",
    "DYNAMIC_ARCHETYPES",
    "HAIRPIN_ARCHETYPES",
    "ARTICULATION_ARCHETYPES",
    "DOT_ARCHETYPES",
    "TUPLET_ARCHETYPES",
    "GRACE_SLASH_ARCHETYPES",
    "ARPEGGIO_ARCHETYPES",
    "COURTESY_ARCHETYPES",
    "BRACE_ARCHETYPES",
    "VOLTA_ARCHETYPES",
    "MULTIBAR_ARCHETYPES",
    "resolve_expressive_archetypes",
    "ANNOTATION_PERSONAS",
    "CANCELLATION_STYLES",
    "MEASURE_NUMBER_STYLES",
    "CHORD_SYMBOL_STYLES",
    "PALM_SMEAR_HANDS",
    "SafeZoneGuard",
    "SPACING_DUCTUS_PROFILES",
    "LIGATURE_PATTERNS",
    "resolve_ductus_param",
    "SEPIA_MODES",
    "ARCHIVAL_LAYOUT_PROFILES",
    "COMPACT_ARCHIVAL_LAYOUT_PROFILES",
    "DENSE_ARCHIVAL_LAYOUT_PROFILES",
    "LARGE_ARCHIVAL_LAYOUT_PROFILES",
    "ALL_ARCHIVAL_LAYOUT_PROFILES",
    "sample_archival_page_geometry",
    "HAIRLINE_INK_MODES",
    "SCANNER_BORDER_MODES",
    "ARCHIVAL_V08_PRESETS",
    "list_archival_v08_presets",
    "get_archival_v08_preset",
    "get_19c_sepia_quartet_preset",
    "resolve_page_and_expressive_profile",
    "sanitize_historical_clean_style",
    "apply_historical_era_profile",
    "apply_sepia_archival_profile",
    "apply_dense_landscape_profile",
    "apply_dense_archival_profile",
    "apply_scan_ink_profile",
    "apply_hairline_ink_profile",
    "apply_archival_border_and_staves_profile",
    "HISTORICAL_ERAS",
    "HISTORICAL_IMPLEMENTS",
    "HISTORICAL_FORBIDDEN_MEDIA",
    "ERA_PRESETS",
    "list_historical_styles",
    # Data structures
    "ParsedScore",
    "PartData",
    "MeasureData",
    "NoteEvent",
    "RestEvent",
    "FiguredBassEvent",
    "HarmonyEvent",
    "RehearsalEvent",
    "StaffLayout",
    "SystemLayout",
    # Jazz leadsheet & ScoreStroke human vector integration
    "JAZZ_LEADSHEET_PRESET",
    "get_jazz_leadsheet_preset",
    "render_jazz_leadsheet_score",
    "ScoreStrokeBank",
    "ScoreStrokeTemplate",
    "load_scorestroke_bank",
    "is_scorestroke_available",
    # Biomechanical pen-motor sampler & B-spline staff curves
    "BiomechanicalMotorSampler",
    "EmpiricalMungConditionalSampler",
    "build_bspline_staff_evaluator",
    "build_bspline_staff_y",
    "clamp_monotonic_note_xs",
    "normalize_scribe_era",
    # Zero-label Sim2Real calibration & Beer-Lambert real-paper compositing
    "MIN_RAW_ANCHOR_PROB",
    "DEFAULT_RAW_ANCHOR_PROB",
    "VARIANCE_RATIO_BOUNDS",
    "ENV_CALIBRATED_PRESET",
    "ENV_REAL_PAPER_BANK",
    "normalize_calibration_era",
    "load_calibrated_preset",
    "sample_calibrated_style_overrides",
    "load_real_paper_bank",
    "sample_real_paper_patch",
    "tile_paper_patch_non_periodic",
    "composite_ink_onto_paper_beer_lambert",
]

# Optional re-exports from sibling modules (sampler & catalog)
try:
    from .sampler import (
        DIFFICULTY_PRESETS,
        INK_PRESETS,
        PAPER_PRESETS,
        ScribeSampler,
        apply_ink_and_paper,
        derive_seed,
    )
except ImportError:
    pass
else:
    __all__.extend(
        [
            "ScribeSampler",
            "derive_seed",
            "DIFFICULTY_PRESETS",
            "INK_PRESETS",
            "PAPER_PRESETS",
            "apply_ink_and_paper",
        ]
    )

try:
    from .catalog import (
        describe_style,
        filter_styles,
    )
except ImportError:
    pass
else:
    __all__.extend(
        [
            "filter_styles",
            "describe_style",
        ]
    )
