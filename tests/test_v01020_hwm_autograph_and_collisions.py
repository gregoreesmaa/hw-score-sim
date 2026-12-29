"""Tests for v0.10.20 Track 3 Step 3.1: HWM autograph pack, cross-voice collisions, M10 entropy, subera/cutaway/time-omit, and Real Book G vs C."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from hw_score_sim import (
    CLEF_ARCHETYPES,
    catalog,
    glyph_variants,
    ml_export,
    modern_presets,
    renderer,
    stroke_engine,
    structural_glyphs,
    styles,
)
from hw_score_sim.musescore_compat import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
)
from hw_score_sim.sampler import ScribeSampler
from hw_score_sim.stroke_engine import StrokeCanvas


def _make_single_voice_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
"""


# ---------------------------------------------------------------------------
# (a) Cross-Voice Unison & 2nd Collision Layout
# ---------------------------------------------------------------------------


def test_cross_voice_collision_resolution_and_single_voice_identity(tmp_path: Path) -> None:
    sp = 16.0
    # 1. Single-voice measure returns bit-identical positions without touching RNG
    sv_events = [
        NoteEvent([2], [None], "quarter", beat_offset=float(i), voice=1)
        for i in range(4)
    ]
    base_xs = [100.0 + i * 60.0 for i in range(4)]
    out_sv = renderer._resolve_cross_voice_collisions(
        sv_events, base_xs, sp=sp, seed=42, sys_idx=0, m_idx=0, s_idx=0, x_lo=80.0, x_hi=360.0
    )
    assert out_sv == base_xs

    # 2. Homogeneous unison (quarter + quarter, matching dots) merges onto exact same x
    ev_hom = [
        NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=1, stem_dir=1),
        NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
    ]
    xs_hom = renderer._resolve_cross_voice_collisions(
        ev_hom, [120.0, 124.5], sp=sp, seed=42, sys_idx=0, m_idx=0, s_idx=0, x_lo=80.0, x_hi=360.0
    )
    assert abs(xs_hom[0] - xs_hom[1]) < 1e-6

    # 3. Heterogeneous unisons (half+quarter, whole+quarter, dotted+undotted) offset >= 1.05 * sp
    cases_het = [
        (
            NoteEvent([4], [None], "half", beat_offset=0.0, voice=1, stem_dir=1),
            NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
        ),
        (
            NoteEvent([4], [None], "whole", beat_offset=0.0, voice=1, stem_dir=0),
            NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
        ),
        (
            NoteEvent([4], [None], "quarter", dots=1, beat_offset=0.0, voice=1, stem_dir=1),
            NoteEvent([4], [None], "quarter", dots=0, beat_offset=0.0, voice=2, stem_dir=-1),
        ),
    ]
    for e1, e2 in cases_het:
        xs_het = renderer._resolve_cross_voice_collisions(
            [e1, e2], [120.0, 120.0], sp=sp, seed=11, sys_idx=0, m_idx=1, s_idx=0, x_lo=80.0, x_hi=360.0
        )
        assert abs(xs_het[1] - xs_het[0]) >= 1.05 * sp - 1e-4

    # 4. Cross-voice 2nds (|step1 - step2| == 1) and inverted voice crossing (v1_min <= v2_max)
    for e1, e2 in (
        (
            NoteEvent([5], [None], "quarter", beat_offset=0.0, voice=1, stem_dir=1),
            NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
        ),
        (
            NoteEvent([3], [None], "quarter", beat_offset=0.0, voice=1, stem_dir=1),
            NoteEvent([5], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
        ),
    ):
        xs_sec = renderer._resolve_cross_voice_collisions(
            [e1, e2], [120.0, 120.0], sp=sp, seed=17, sys_idx=0, m_idx=2, s_idx=0, x_lo=80.0, x_hi=360.0
        )
        dx_sp = abs(xs_sec[1] - xs_sec[0]) / sp
        assert 1.05 - 1e-4 <= dx_sp <= 1.15 + 1e-4

    # 5. End-to-end determinism with motor_physics_prob == 0.0 on polyphonic score
    poly_score = ParsedScore(
        title="Poly Collision Test",
        source_path="<poly>",
        parts=[
            PartData(
                name="Piano",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=1,
                        clef="G-2",
                        time_sig=(4, 4),
                        voices_present=(1, 2),
                        events=[
                            NoteEvent([5], [None], "quarter", beat_offset=0.0, voice=1, stem_dir=1),
                            NoteEvent([4], [None], "quarter", beat_offset=0.0, voice=2, stem_dir=-1),
                            NoteEvent([4], [None], "half", beat_offset=1.0, voice=1, stem_dir=1),
                            NoteEvent([4], [None], "quarter", beat_offset=1.0, voice=2, stem_dir=-1),
                            NoteEvent([4], [None], "quarter", beat_offset=2.0, voice=2, stem_dir=-1),
                            NoteEvent([3], [None], "quarter", beat_offset=3.0, voice=1, stem_dir=1),
                            NoteEvent([5], [None], "quarter", beat_offset=3.0, voice=2, stem_dir=-1),
                        ],
                    )
                ],
            )
        ],
    )
    st = dict(styles.get_style("autograph_classical_sepia_quartet"))
    st["motor_physics_prob"] = 0.0
    p_a = tmp_path / "poly_a.png"
    p_b = tmp_path / "poly_b.png"
    gt_a = renderer.render_score_handwritten(
        poly_score, st, p_a, seed=99, page_w=900, page_h=500, clean_paper=True, motor_physics_prob=0.0
    )
    gt_b = renderer.render_score_handwritten(
        poly_score, st, p_b, seed=99, page_w=900, page_h=500, clean_paper=True, motor_physics_prob=0.0
    )
    assert gt_a["spatial_v6"]["onset_inversions"] == 0
    assert np.array_equal(p_a.read_bytes(), p_b.read_bytes())


# ---------------------------------------------------------------------------
# (b) m10_distractors Normalized Shannon Entropy H_norm >= 0.30 across 300 draws
# ---------------------------------------------------------------------------


def test_m10_distractors_shannon_entropy_ge_030_across_300_draws(tmp_path: Path) -> None:
    xml_path = tmp_path / "m10.musicxml"
    xml_path.write_text(_make_single_voice_xml(), encoding="utf-8")

    # Verify sample_v70_variance_options raises m10_distractor_prob to [0.32, 0.44]
    rng = np.random.default_rng(2026)
    probs = [
        styles.sample_v70_variance_options({"name": "test_style", "era": "romantic"}, rng)["m10_distractor_prob"]
        for _ in range(50)
    ]
    assert all(0.32 <= p <= 0.44 for p in probs)

    # Sample 300 style configurations and verify H_norm >= 0.30 across rendered/drawn distractors
    sampler = ScribeSampler(preset="everyday", era="all", master_seed=1234)
    counts: Counter[str] = Counter()
    all_categories = ("none", "open_string_0", "circled_string", "rh_fingering", "volti_subito", "roman_string")
    n_draws = 300
    for i in range(n_draws):
        st, rseed = sampler.sample(f"m10_piece_{i:04d}", variant_idx=0)
        p_dist = float(st.get("m10_distractor_prob", 0.0) or 0.0)
        draw_rng = np.random.default_rng((int(rseed) ^ 0x4D3130) & 0x7FFFFFFF)
        if p_dist > 0.0 and float(draw_rng.random()) < p_dist:
            _all_d = ("open_string_0", "circled_string", "rh_fingering", "volti_subito", "roman_string")
            _n_pick = int(draw_rng.integers(1, 3))
            picks = [str(_all_d[int(idx)]) for idx in draw_rng.choice(len(_all_d), size=_n_pick, replace=False)]
            for pk in picks:
                counts[pk] += 1
        else:
            counts["none"] += 1

    total = sum(counts.values())
    h_val = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    h_norm = h_val / math.log(len(all_categories))
    assert h_norm >= 0.30, f"Normalized Shannon entropy too low: {h_norm:.3f}, counts={dict(counts)}"
    assert counts["none"] / n_draws >= 0.45  # ~60% distractor-free pages

    # Verify explicit roman_string distractor renders cleanly with 0 prose/GT leak
    st_rom = dict(styles.get_style("autograph_romantic_dense_ledger"))
    st_rom["m10_distractors"] = ["roman_string"]
    sample = ml_export.render_sample(xml_path, st_rom, seed=55, page_w=900, page_h=600, include_musicxml=True)
    assert "roman_string" in sample.meta.get("m10_distractors", [])
    assert not any(
        b.get("text") in ("I", "II", "III", "IV") and b.get("class_name") != "part_label"
        for b in sample.meta.get("prose_boxes", [])
    )


# ---------------------------------------------------------------------------
# (c) hw_meta.subera 100% Populated + hide_empty_staves Cutaway Invariance
# ---------------------------------------------------------------------------


def test_hw_meta_subera_100pct_and_cutaway_hide_empty_parity() -> None:
    # 1. Modern presets resolve cleanly to contemporary_1960_2026 (unless aged_manila)
    for mp_name in modern_presets.MODERN_PRESET_NAMES:
        st_mp = modern_presets.get_modern_preset(mp_name, seed=7, jitter=False)
        st_mp_clean = {k: v for k, v in st_mp.items() if k != "subera"}
        hm = ml_export.build_hw_meta({"style": mp_name, "era": "20c_21c"}, st_mp_clean)
        assert hm["subera"] == "contemporary_1960_2026"

    # 2. Archival 20c styles resolve cleanly to early_20c_1900_1959
    for arch_name in ("stravinsky_stravigor_nib", "hero_stravinsky_morges_fine_pen", "wild_20c_stravinsky_needle_vellum"):
        st_a = styles.get_style(arch_name)
        hm_a = ml_export.build_hw_meta({"style": arch_name, "era": st_a.get("era")}, st_a)
        assert hm_a["subera"] == "early_20c_1900_1959"

    # 3. Unknown/empty era never emits empty or "unknown" subera in build_hw_meta or to_canonical_row
    hm_unk = ml_export.build_hw_meta({"style": "mystery_style", "era": ""}, {"name": "mystery_style"})
    assert hm_unk["subera"] in ml_export.HW_META_SUBERAS
    row_fix = ml_export.to_canonical_row(
        {
            "page_w": 1200,
            "page_h": 1600,
            "era": "",
            "style": "mystery_style",
            "systems": [{"is_blank_prerule": False, "measure_start": 0, "measure_end": 4, "staves": [{}]}],
            "canonical_row": {"hw_meta": {"subera": "unknown", "era_bucket": "unknown"}},
        }
    )
    assert row_fix["hw_meta"]["subera"] in ml_export.HW_META_SUBERAS

    # 4. hide_empty_staves cutaway invariance: non-cutaway render never falsely flags True
    xml_sv = _make_single_voice_xml()
    st_cut_dirty = dict(styles.get_style("autograph_20c_modern_fineliner_conductor"))
    st_cut_dirty["hide_empty_staves"] = True
    sample_no_cut = ml_export.render_sample(
        xml_sv, st_cut_dirty, seed=14, page_w=1000, page_h=600, hide_empty_staves=False, include_musicxml=True
    )
    assert sample_no_cut.meta["hide_empty_staves"] is False
    assert sample_no_cut.meta["micro_v6"]["hide_empty_staves"] is False
    assert sample_no_cut.meta["micro_v6"]["gt_invariance_ok"] is True


# ---------------------------------------------------------------------------
# (d) omit_cont_time_prob omits redundant initial time sigs while keeping meas.time_change
# ---------------------------------------------------------------------------


def test_omit_cont_time_prob_preserves_time_change_and_default_bit_identity(tmp_path: Path) -> None:
    assert "omit_cont_time_prob" in styles._NUMERIC_CLAMP_BOUNDS
    assert styles._OPTIONAL_NUMERIC_DEFAULTS.get("omit_cont_time_prob") == 0.0
    st = styles.validate_style(dict(styles.get_style("autograph_classical_sepia_quartet"), omit_cont_time_prob=0.5))
    assert st["omit_cont_time_prob"] == 0.5

    # Score with meter change in every continuation measure after bar 1 so any sys>=1 bar 0 has time_change
    measures = [
        MeasureData(
            number=i + 1,
            clef="G-2",
            time_sig=(3, 4) if (i >= 1 and i % 2 == 1) else (4, 4),
            time_change=(i >= 2),
            events=[
                NoteEvent([4], [None], "quarter", beat_offset=float(b), voice=1)
                for b in range(3 if (i >= 1 and i % 2 == 1) else 4)
            ],
        )
        for i in range(10)
    ]
    sc = ParsedScore(title="Meter Change", source_path="<meter>", parts=[PartData("Vln", 0, measures)])
    st_base = dict(styles.get_style("autograph_classical_sepia_quartet"))
    p0 = tmp_path / "base0.png"
    p1 = tmp_path / "base1.png"
    gt0 = renderer.render_score_handwritten(sc, st_base, p0, seed=21, page_w=720, page_h=1200, clean_paper=True)
    gt1 = renderer.render_score_handwritten(
        sc, st_base, p1, seed=21, page_w=720, page_h=1200, clean_paper=True, omit_cont_time_prob=0.0
    )
    assert np.array_equal(p0.read_bytes(), p1.read_bytes())
    assert gt0["omit_cont_time_prob"] == 0.0

    # With omit_cont_time_prob=1.0 on continuation system, explicit meas.time_change MUST stay visible!
    p_on = tmp_path / "on.png"
    gt_on = renderer.render_score_handwritten(
        sc, st_base, p_on, seed=21, page_w=720, page_h=1200, clean_paper=True, omit_cont_time_prob=1.0
    )
    assert gt_on["omit_cont_time_prob"] == 1.0
    active_on = [s for s in gt_on["systems"] if not s.get("is_blank_prerule")]
    assert len(active_on) >= 2
    arr_on = np.asarray(ml_export.Image.open(p_on).convert("RGB"))
    sys1_st = active_on[1]["staves"][0]
    sp1 = float(sys1_st["sp"])
    yc1 = float(sys1_st["y_center"])
    xl1 = float(sys1_st["x_left"])
    ts_ink = int(
        (
            arr_on[
                max(0, int(yc1 - 2.5 * sp1)) : min(arr_on.shape[0], int(yc1 + 2.5 * sp1)),
                max(0, int(xl1 + 2.5 * sp1)) : min(arr_on.shape[1], int(xl1 + 5.8 * sp1)),
            ].mean(axis=2)
            < 180
        ).sum()
    )
    assert ts_ink > 35, f"Explicit meas.time_change disappeared under omit_cont_time_prob=1.0 (ink={ts_ink})"


# ---------------------------------------------------------------------------
# (e) Real Book G vs C Glyph Distinctiveness
# ---------------------------------------------------------------------------


def test_realbook_g_vs_c_stroke_distinctiveness() -> None:
    sp = 18.0
    st = dict(modern_presets.get_jazz_leadsheet_preset(seed=11, jitter=False), use_stroke_font_only=True)
    c_g = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    c_c = StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
    renderer._draw_handwritten_text(c_g, stroke_engine, "G", 30.0, 80.0, sp * 1.5, (0.0, 0.0, 0.0), st, np.random.default_rng(3))
    renderer._draw_handwritten_text(c_c, stroke_engine, "C", 30.0, 80.0, sp * 1.5, (0.0, 0.0, 0.0), st, np.random.default_rng(3))

    arr_g = c_g.buf.mean(axis=2)
    arr_c = c_c.buf.mean(axis=2)
    # G must have substantial extra ink from its inward horizontal crossbar + vertical descender spur
    extra_g_ink = int(((arr_c - arr_g) > 0.15).sum())
    assert extra_g_ink >= 40, f"G stroke too close to C (extra_g_ink={extra_g_ink})"
    assert len(renderer._STROKE_FONT["G"]) >= 3


# ---------------------------------------------------------------------------
# (f) 5 New HWM Autograph Pack Styles + Dense Ledger + Clef Chirality
# ---------------------------------------------------------------------------


NEW_AUTOGRAPH_STYLES = (
    "autograph_classical_sepia_quartet",
    "autograph_french_impressionist_pencil",
    "autograph_romantic_dense_ledger",
    "autograph_20c_modern_fineliner_conductor",
    "autograph_20c_rehearsal_ballpoint",
)


def test_hwm_autograph_pack_styles_valid_unique_and_clef_chirality() -> None:
    all_names = styles.list_styles()
    assert len(all_names) == 239

    for name in NEW_AUTOGRAPH_STYLES:
        assert name in all_names
        st = styles.get_style(name)
        styles.validate_style(st, name=name)
        desc = catalog.describe_style(name)
        assert desc["era"] in catalog.CANONICAL_ERAS
        assert ml_export.normalize_canonical_era(st.get("era"), st) in ("<=18c", "19c", "20c_21c")

        # Per-instance uniqueness (never identical stamps)
        rng = np.random.default_rng(2026)
        c1 = StrokeCanvas(96, 96, (1.0, 1.0, 1.0))
        glyph_variants.draw_notehead(c1, "filled", 48.0, 48.0, 16.0, (0.1, 0.1, 0.1), st, rng)
        c2 = StrokeCanvas(96, 96, (1.0, 1.0, 1.0))
        glyph_variants.draw_notehead(c2, "filled", 48.0, 48.0, 16.0, (0.1, 0.1, 0.1), st, rng)
        assert int(np.abs(c1.to_uint8().astype(np.int16) - c2.to_uint8().astype(np.int16)).sum()) > 0

    # Verify dense 3-6 stacked ledger lines render cleanly with zero vertical bleed/collapse
    st_dl = styles.get_style("autograph_romantic_dense_ledger")
    c_led = StrokeCanvas(200, 160, (1.0, 1.0, 1.0), rng=np.random.default_rng(19))
    glyph_variants.draw_ledger_lines(
        c_led, 80.0, 140.0, 14.0, [10, 12, 14, 16, 18, 20], (0.1, 0.1, 0.1), st_dl, np.random.default_rng(19)
    )
    led_ink = (c_led.buf.mean(axis=2) < 0.85)
    assert int(led_ink.sum()) > 120
    # Verify clear white space between stacked ledger lines (at least 4 distinct row bands)
    row_has_ink = led_ink.any(axis=1)
    transitions = int(np.sum(row_has_ink[1:] & ~row_has_ink[:-1]))
    assert transitions >= 5, f"Stacked ledger lines collapsed vertically (bands={transitions})"

    # Verify asymmetric clef chirality across CLEF_ARCHETYPES
    for ck in ("G-2", "F-4", "C-3"):
        for arch in CLEF_ARCHETYPES[:8]:
            st_c = dict(styles.get_style("autograph_classical_sepia_quartet"), clef_archetype=arch)
            cc = StrokeCanvas(140, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(7))
            structural_glyphs.draw_clef_variant(cc, 60.0, 70.0, 14.0, ck, arch, st_c, np.random.default_rng(7), (0.0, 0.0, 0.0))
            arr_c = cc.buf.mean(axis=2)
            # Horizontal mirror must differ substantially (chiral, never left-right symmetric)
            diff_mirror = float(np.abs(arr_c - arr_c[:, ::-1]).sum())
            assert diff_mirror > 25.0, f"Clef {ck} / {arch} lacked asymmetric chirality (diff={diff_mirror:.1f})"
