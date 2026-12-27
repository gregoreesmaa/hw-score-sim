"""Targeted unit tests for v47 learned distributions & anti-heuristic upgrades in hw-score-sim.

Covers:
1. Opt-in 18c-19c calligraphic ``key-1`` vs ``key+1`` hard-negative boost
   (``v47_keysig_18c19c_boost``).
2. Cutaway ``hide_empty_staves=True`` suppression on continuation systems with
   synchronized per-system MusicXML/beKern alignment and ``ml_export`` metadata.
3. Opt-in handwritten ``%`` measure-repeat injection (``v47_mrep_inject_prob``)
   with synchronized ``mrep-1`` MusicXML/beKern ground truth.
4. Strict bit-identical legacy behavior when all ``v47`` options remain at defaults.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hw_score_sim import (
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    export_score_to_musicxml,
    glyph_variants,
    inject_v47_measure_repeats,
    is_18c_19c_historical_era,
    ml_export,
    parse_score,
    profile_resolver,
    renderer,
    resolve_keysig_hard_negative_prob,
    structural_glyphs,
    styles,
)


def _make_identical_bars_score(*, fifths: int = -1, n_bars: int = 8) -> ParsedScore:
    """Build a single-staff score with consecutive identical beamed bars + a tied bar pair."""
    measures = []
    for m_i in range(n_bars):
        is_tied_src = (m_i == 4)
        is_tied_dst = (m_i == 5)
        if is_tied_src or is_tied_dst:
            evs = [
                NoteEvent(
                    staff_steps=[3],
                    accidentals=[None],
                    duration_kind="whole",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("A", 4, 0)],
                    tie_starts=[is_tied_src],
                    tie_stops=[is_tied_dst],
                )
            ]
        elif m_i in (0, 1, 2, 3):
            # 4 consecutive identical beamed eighth-note pairs (different beam_group IDs per bar)
            bg = m_i + 1
            evs = [
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="eighth",
                    beat_offset=0.0,
                    beam_group=bg,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                ),
                NoteEvent(
                    staff_steps=[4],
                    accidentals=[None],
                    duration_kind="eighth",
                    beat_offset=0.5,
                    beam_group=bg,
                    voice=1,
                    pitches_info=[("B", 4, -1 if fifths < 0 else 0)],
                ),
                NoteEvent(
                    staff_steps=[3],
                    accidentals=[None],
                    duration_kind="half",
                    beat_offset=1.0,
                    voice=1,
                    pitches_info=[("A", 4, 0)],
                ),
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="quarter",
                    beat_offset=3.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                ),
            ]
        else:
            # Distinct trailing measures
            evs = [
                NoteEvent(
                    staff_steps=[2 + (m_i % 4)],
                    accidentals=[None],
                    duration_kind="whole",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                )
            ]
        measures.append(
            MeasureData(
                number=m_i + 1,
                clef="G-2",
                key_fifths=fifths,
                time_sig=(4, 4),
                barline="final" if m_i == n_bars - 1 else "single",
                events=evs,
            )
        )
    return ParsedScore(
        title="V47 Identical Bars",
        source_path="<inline_v47>",
        parts=[PartData(name="Violin I", staff_index=0, abbreviation="Vln. I", measures=measures)],
    )


def _make_multistaff_cutaway_score(*, hide_empty_staves: bool = False) -> ParsedScore:
    """Build a 4-staff score where parts 1 and 2 are all-rest from bar 4 onward."""
    n_bars = 12
    part_names = ("Flute", "Oboe", "Violin", "Cello")
    parts = []
    for p_i, pname in enumerate(part_names):
        p_measures = []
        clef = "F-4" if p_i == 3 else "G-2"
        for m_i in range(n_bars):
            if p_i in (0, 3) or m_i < 2:
                step = 2 + (m_i % 4)
                pinfo = [("D", 3, 0)] if p_i == 3 else [("G", 4, 0)]
                evs = [
                    NoteEvent(
                        staff_steps=[step],
                        accidentals=[None],
                        duration_kind="half",
                        beat_offset=0.0,
                        voice=1,
                        pitches_info=pinfo,
                    ),
                    NoteEvent(
                        staff_steps=[step + 1],
                        accidentals=[None],
                        duration_kind="half",
                        beat_offset=2.0,
                        voice=1,
                        pitches_info=pinfo,
                    ),
                ]
            else:
                evs = [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]
            p_measures.append(
                MeasureData(
                    number=m_i + 1,
                    clef=clef,
                    key_fifths=-1,
                    time_sig=(4, 4),
                    barline="final" if m_i == n_bars - 1 else "single",
                    events=evs,
                )
            )
        parts.append(
            PartData(
                name=pname,
                staff_index=p_i,
                abbreviation=f"{pname[:3]}.",
                raw_part_name=pname,
                measures=p_measures,
            )
        )
    return ParsedScore(
        title="Cutaway Quartet",
        source_path="<inline_cutaway>",
        parts=parts,
        hide_empty_staves=hide_empty_staves,
    )


# ---------------------------------------------------------------------------
# 1. Default bit-identical legacy guarantees
# ---------------------------------------------------------------------------


def test_v47_defaults_preserve_bit_identical_legacy_outputs(tmp_path: Path) -> None:
    base_st = styles.get_style("baroque_quill_neat")
    res_def = profile_resolver.resolve_page_and_expressive_profile(dict(base_st), clean_paper=True)
    res_off = profile_resolver.resolve_page_and_expressive_profile(
        dict(base_st), clean_paper=True, v47_keysig_18c19c_boost=False, fifths=-1
    )
    assert res_def == res_off
    assert "v47_keysig_18c19c_boost" not in res_def
    assert res_def["keysig_hard_negative_prob"] == pytest.approx(0.20, abs=1e-6)

    rng_a = np.random.default_rng(77)
    rng_b = np.random.default_rng(77)
    v70_def = styles.sample_v70_variance_options(dict(base_st), rng_a)
    v70_off = styles.sample_v70_variance_options(
        dict(base_st), rng_b, v47_keysig_18c19c_boost=False, v47_mrep_inject_prob=0.0
    )
    assert v70_def == v70_off
    assert "v47_keysig_18c19c_boost" not in v70_def
    assert "v47_mrep_inject_prob" not in v70_def

    score = _make_identical_bars_score(fifths=-1, n_bars=6)
    assert inject_v47_measure_repeats(score, 0.0) is score

    png_a = tmp_path / "legacy_a.png"
    png_b = tmp_path / "legacy_b.png"
    gt_a = renderer.render_score_handwritten(score, "baroque_quill_neat", png_a, seed=19, page_w=1000, page_h=800, clean_paper=True)
    gt_b = renderer.render_score_handwritten(
        score,
        "baroque_quill_neat",
        png_b,
        seed=19,
        page_w=1000,
        page_h=800,
        clean_paper=True,
        hide_empty_staves=False,
        v47_keysig_18c19c_boost=False,
        v47_mrep_inject_prob=0.0,
    )
    assert png_a.read_bytes() == png_b.read_bytes()
    gt_a_cmp = {k: v for k, v in gt_a.items() if k != "source_path"}
    gt_b_cmp = {k: v for k, v in gt_b.items() if k != "source_path"}
    assert gt_a_cmp == gt_b_cmp
    assert "hide_empty_staves" not in gt_a
    assert "mrep_injected_measures" not in gt_a


# ---------------------------------------------------------------------------
# 2. 18c-19c Calligraphic key-1 vs key+1 Hard-Negative Boost
# ---------------------------------------------------------------------------


def test_v47_keysig_18c19c_boost_era_and_fifths_gating() -> None:
    for hist_name in ("baroque_quill_neat", "mozart_flowing_cursive", "beethoven_hurried_autograph", "19c_sepia_quartet"):
        st_h = styles.get_style(hist_name)
        assert is_18c_19c_historical_era(st_h) is True
        for f_boost in (-2, -1, 1, 2):
            assert resolve_keysig_hard_negative_prob(st_h, fifths=f_boost, v47_keysig_18c19c_boost=True) == pytest.approx(0.40)
            res = profile_resolver.resolve_page_and_expressive_profile(
                dict(st_h), clean_paper=True, v47_keysig_18c19c_boost=True, fifths=f_boost
            )
            assert res["keysig_hard_negative_prob"] == pytest.approx(0.40)
        for f_other in (0, -3, 3, -5, 6):
            assert resolve_keysig_hard_negative_prob(st_h, fifths=f_other, v47_keysig_18c19c_boost=True) == pytest.approx(0.20)
        # Explicit caller override must still win over v47 boost
        st_explicit = profile_resolver.resolve_page_and_expressive_profile(
            dict(st_h, keysig_hard_negative_prob=0.0, v47_keysig_18c19c_boost=True), clean_paper=True
        )
        assert resolve_keysig_hard_negative_prob(st_explicit, fifths=-1) == pytest.approx(0.0)

    # Modern 20c-21c and Renaissance eras must NOT get the 18c-19c boost
    for non_target in (
        styles.get_style("modern_jazz_lead_sheet"),
        {"name": "modern_pencil_stub", "era": "contemporary", "modern_preset": "modern_pencil_hb"},
        {"name": "tablet_stub", "era": "contemporary", "is_tablet_stylus": True},
        {"name": "renaissance_choirbook_stub", "era": "renaissance"},
    ):
        assert is_18c_19c_historical_era(non_target) is False
        assert resolve_keysig_hard_negative_prob(non_target, fifths=-1, v47_keysig_18c19c_boost=True) == pytest.approx(0.20)


def test_v47_keysig_18c19c_boost_renderer_wiring_and_distribution(tmp_path: Path) -> None:
    observed_probs: list[float] = []
    observed_archs: list[str] = []
    orig_sample_fn = structural_glyphs.sample_keysig_archetype_for_fifths

    def _spy_sample(fifths: int, rng: np.random.Generator, hard_negative_prob: float = 0.20) -> str:
        observed_probs.append(float(hard_negative_prob))
        arch = orig_sample_fn(fifths, rng, hard_negative_prob=hard_negative_prob)
        observed_archs.append(arch)
        return arch

    score_m1 = _make_identical_bars_score(fifths=-1, n_bars=2)
    score_p1 = _make_identical_bars_score(fifths=1, n_bars=2)
    score_p4 = _make_identical_bars_score(fifths=4, n_bars=2)
    st_19c = styles.get_style("19c_sepia_quartet")

    with mock.patch.object(structural_glyphs, "sample_keysig_archetype_for_fifths", side_effect=_spy_sample):
        for s_i in range(40):
            renderer.render_score_handwritten(
                score_m1,
                dict(st_19c),
                tmp_path / f"m1_{s_i}.png",
                seed=100 + s_i,
                page_w=700,
                page_h=450,
                clean_paper=True,
                v47_keysig_18c19c_boost=True,
            )
        m1_probs = list(observed_probs)
        m1_archs = list(observed_archs)
        observed_probs.clear()
        observed_archs.clear()

        for s_i in range(40):
            renderer.render_score_handwritten(
                score_p1,
                dict(st_19c),
                tmp_path / f"p1_{s_i}.png",
                seed=200 + s_i,
                page_w=700,
                page_h=450,
                clean_paper=True,
                v47_keysig_18c19c_boost=True,
            )
        p1_probs = list(observed_probs)
        p1_archs = list(observed_archs)
        observed_probs.clear()
        observed_archs.clear()

        # |fifths|=4 stays at 0.20 even with v47_keysig_18c19c_boost=True
        renderer.render_score_handwritten(
            score_p4,
            dict(st_19c),
            tmp_path / "p4.png",
            seed=300,
            page_w=700,
            page_h=450,
            clean_paper=True,
            v47_keysig_18c19c_boost=True,
        )
        p4_probs = list(observed_probs)

    assert m1_probs and all(p == pytest.approx(0.40) for p in m1_probs)
    assert p1_probs and all(p == pytest.approx(0.40) for p in p1_probs)
    assert p4_probs and all(p == pytest.approx(0.20) for p in p4_probs)
    assert "flat_sharp_lookalike_hardneg" in m1_archs
    assert "sharp_flat_lookalike_hardneg" in p1_archs
    assert "sharp_flat_lookalike_hardneg" not in m1_archs
    assert "flat_sharp_lookalike_hardneg" not in p1_archs


# ---------------------------------------------------------------------------
# 3. Cutaway hide_empty_staves Support
# ---------------------------------------------------------------------------


def test_cutaway_hide_empty_staves_suppresses_staves_and_syncs_ml_export(tmp_path: Path) -> None:
    score = _make_multistaff_cutaway_score(hide_empty_staves=False)
    st = dict(styles.get_style("beethoven_hurried_autograph"))
    st["bars_per_system"] = 4

    # Default (hide_empty_staves=False): all 4 staves on all 3 systems
    sample_off = ml_export.render_sample(
        score,
        st,
        seed=31,
        page_w=1400,
        page_h=2000,
        clean_paper=True,
        include_musicxml=True,
    )
    active_off = [s for s in sample_off.meta["systems"] if not s["is_blank_prerule"]]
    assert [len(s["staves"]) for s in active_off] == [4, 4, 4]
    assert sample_off.meta["micro_v6"]["hide_empty_staves"] is False

    # Opt-in hide_empty_staves=True: System 0 keeps 4 staves, System 1 & 2 suppress Oboe/Violin -> 2 staves
    sample_on = ml_export.render_sample(
        score,
        st,
        seed=31,
        page_w=1400,
        page_h=2000,
        clean_paper=True,
        include_musicxml=True,
        hide_empty_staves=True,
    )
    active_on = [s for s in sample_on.meta["systems"] if not s["is_blank_prerule"]]
    assert len(active_on) == 3
    assert [len(s["staves"]) for s in active_on] == [4, 2, 2]
    assert active_on[0]["part_indices"] == [0, 1, 2, 3]
    assert active_on[1]["part_indices"] == [0, 3]
    assert active_on[2]["part_indices"] == [0, 3]

    # ml_export metadata & canonical_row accurately reflect hide_empty_staves=True
    assert sample_on.meta["hide_empty_staves"] is True
    assert sample_on.meta["micro_v6"]["hide_empty_staves"] is True
    assert sample_on.meta["canonical_row"]["micro_v6"]["hide_empty_staves"] is True

    # Per-system MusicXML slices match exact rendered staves (critical for beKern alignment)
    root_s0 = ET.fromstring(sample_on.musicxml_systems[0])
    root_s1 = ET.fromstring(sample_on.musicxml_systems[1])
    assert [sp.findtext("part-name") for sp in root_s0.findall("part-list/score-part")] == [
        "Flute", "Oboe", "Violin", "Cello"
    ]
    assert [sp.findtext("part-name") for sp in root_s1.findall("part-list/score-part")] == [
        "Flute", "Cello"
    ]
    assert len(root_s1.findall("part")) == 2

    # Round-trip MusicXML hideEmptyStaves preservation
    score_cut = _make_multistaff_cutaway_score(hide_empty_staves=True)
    xml_out = export_score_to_musicxml(score_cut, tmp_path / "cutaway_rt.musicxml")
    reparsed = parse_score(xml_out)
    assert reparsed.hide_empty_staves is True


# ---------------------------------------------------------------------------
# 4. Handwritten '%' Measure-Repeat Injection (beKern Synchronized)
# ---------------------------------------------------------------------------


def test_v47_mrep_inject_prob_helper_and_bekern_sync(tmp_path: Path) -> None:
    score = _make_identical_bars_score(fifths=-1, n_bars=8)
    # Verify caller's score is untouched when inplace=False
    injected = inject_v47_measure_repeats(score, v47_mrep_inject_prob=1.0, seed=42, inplace=False)
    assert all(m.measure_repeat == 0 for m in score.parts[0].measures)

    mreps = [m.measure_repeat for m in injected.parts[0].measures]
    # Bar 0 is the model bar (0); bars 1, 2, 3 are identical beamed bars -> 1;
    # bar 4->5 have cross-measure ties -> must stay 0; bars 6, 7 differ -> 0.
    assert mreps == [0, 1, 1, 1, 0, 0, 0, 0]
    for idx in (1, 2, 3):
        evs = injected.parts[0].measures[idx].events
        assert len(evs) == 1 and isinstance(evs[0], RestEvent) and evs[0].is_measure_rest

    # Render with export_train_dir + ml_export.render_sample and verify '%' draws + MusicXML <measure-repeat> sync
    st = dict(styles.get_style("real_book_1970s_felt_tip"))
    st["dense_archival"] = True
    st["dense_archival_bars_per_sys"] = 8
    train_dir = tmp_path / "train_sys"
    with mock.patch.object(glyph_variants, "draw_measure_repeat", wraps=glyph_variants.draw_measure_repeat) as spy_mrep:
        gt = renderer.render_score_handwritten(
            score,
            st,
            tmp_path / "mrep_page.png",
            seed=55,
            page_w=1600,
            page_h=900,
            clean_paper=True,
            export_train_dir=train_dir,
            v47_mrep_inject_prob=1.0,
        )
        assert spy_mrep.call_count == 3
    assert gt["layer3_counts"]["ditto_repeats"] == 3
    assert gt["mrep_injected_measures"] == [[0, 1], [0, 2], [0, 3]]

    sys0_xml = ET.fromstring(Path(gt["train_exports"][0]["musicxml"]).read_text(encoding="utf-8"))
    mrep_els = sys0_xml.findall(".//measure-style/measure-repeat")
    assert [(el.attrib.get("type"), el.text) for el in mrep_els] == [("start", "1"), ("stop", None)]

    # ml_export.render_sample keeps musicxml_systems synchronized with mrep-1 (<measure-repeat>)
    sample_mrep = ml_export.render_sample(
        score,
        st,
        seed=55,
        page_w=1600,
        page_h=900,
        clean_paper=True,
        include_musicxml=True,
        v47_mrep_inject_prob=1.0,
    )
    assert sample_mrep.meta["layer3_counts"]["ditto_repeats"] == 3
    assert sample_mrep.meta["mrep_injected_measures"] == [[0, 1], [0, 2], [0, 3]]
    ml_xml = ET.fromstring(sample_mrep.musicxml_systems[0])
    ml_mreps = ml_xml.findall(".//measure-style/measure-repeat")
    assert [(el.attrib.get("type"), el.text) for el in ml_mreps] == [("start", "1"), ("stop", None)]

    # Continuation system boundary guard: never leave an orphan mrep-1 at system start
    all_identical = ParsedScore(
        title="All Identical 10 Bars",
        source_path="<inline_all_id>",
        parts=[
            PartData(
                name="Violin I",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=m_i + 1,
                        clef="G-2",
                        key_fifths=-1,
                        time_sig=(4, 4),
                        barline="final" if m_i == 9 else "single",
                        events=[
                            NoteEvent(
                                staff_steps=[2],
                                accidentals=[None],
                                duration_kind="whole",
                                beat_offset=0.0,
                                voice=1,
                                pitches_info=[("G", 4, 0)],
                            )
                        ],
                    )
                    for m_i in range(10)
                ],
            )
        ],
    )
    gt_2sys = renderer.render_score_handwritten(
        all_identical,
        dict(styles.get_style("real_book_1970s_felt_tip")),
        tmp_path / "mrep_2sys.png",
        seed=55,
        page_w=1400,
        page_h=1200,
        clean_paper=True,
        export_train_dir=tmp_path / "train_2sys",
        v47_mrep_inject_prob=1.0,
    )
    assert len(gt_2sys["train_exports"]) >= 2
    for exp_sys in gt_2sys["train_exports"]:
        sys_xml = ET.fromstring(Path(exp_sys["musicxml"]).read_text(encoding="utf-8"))
        first_meas = sys_xml.find("part/measure")
        assert first_meas is not None
        assert first_meas.find(".//measure-repeat") is None, "Continuation system must not start with orphan mrep-1"


def test_v47_mrep_rng_invariance_secondary_attrs_and_hide_empty_sync(tmp_path: Path) -> None:
    # 1. Excluding system_starts must not shift downstream RNG draws when 0 < prob < 1
    bars = [
        MeasureData(
            number=m_i + 1,
            clef="G-2",
            key_fifths=0,
            time_sig=(4, 4),
            barline="single",
            events=[
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="whole",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                )
            ],
        )
        for m_i in range(12)
    ]
    base_score = ParsedScore(
        title="RNG Invariance",
        source_path="<inline_rng>",
        parts=[PartData(name="P1", staff_index=0, measures=bars)],
    )
    inj_all = inject_v47_measure_repeats(base_score, v47_mrep_inject_prob=0.5, seed=123, inplace=False)
    inj_skip = inject_v47_measure_repeats(
        base_score, v47_mrep_inject_prob=0.5, seed=123, system_starts=[2, 5], inplace=False
    )
    assert inj_skip.parts[0].measures[2].measure_repeat == 0
    assert inj_skip.parts[0].measures[5].measure_repeat == 0
    for idx in range(len(bars)):
        if idx in (2, 5):
            continue
        assert inj_skip.parts[0].measures[idx].measure_repeat == inj_all.parts[0].measures[idx].measure_repeat

    # 2. Secondary NoteEvent attributes distinguish measures in _measure_repeat_content_signature
    secondary_overrides = [
        {"noteheads": ["x"]},
        {"courtesy_accidentals": [True]},
        {"strings": [2]},
        {"frets": [5]},
        {"bends": [(1.0, False, False)]},
        {"fingerings": ["3"]},
        {"sticking": "R"},
        {"is_cue": True},
        {"grace_slash": True, "is_grace": True},
    ]
    for ov in secondary_overrides:
        m0 = MeasureData(
            number=1,
            clef="G-2",
            key_fifths=0,
            time_sig=(4, 4),
            events=[
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="quarter",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                )
            ],
        )
        m1 = MeasureData(
            number=2,
            clef="G-2",
            key_fifths=0,
            time_sig=(4, 4),
            events=[
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="quarter",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                    **ov,
                )
            ],
        )
        sc_diff = ParsedScore(
            title="Secondary Attrs",
            source_path="<inline_sec>",
            parts=[PartData(name="P1", staff_index=0, measures=[m0, m1])],
        )
        inj_diff = inject_v47_measure_repeats(sc_diff, v47_mrep_inject_prob=1.0, seed=7, inplace=False)
        assert inj_diff.parts[0].measures[1].measure_repeat == 0, f"Expected no mrep when {ov} differs"

    # 3. Multi-system cascading mrep stabilization loop never leaves an orphan mrep-1 at any system start
    long_bars = [
        MeasureData(
            number=m_i + 1,
            clef="G-2",
            key_fifths=0,
            time_sig=(4, 4),
            barline="final" if m_i == 23 else "single",
            events=[
                NoteEvent(
                    staff_steps=[2 + (k % 3)],
                    accidentals=[None],
                    duration_kind="quarter",
                    beat_offset=float(k),
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                )
                for k in range(4)
            ],
        )
        for m_i in range(24)
    ]
    sc_long = ParsedScore(
        title="Cascade Stabilization",
        source_path="<inline_cascade>",
        parts=[PartData(name="P1", staff_index=0, measures=long_bars)],
    )
    gt_cascade = renderer.render_score_handwritten(
        sc_long,
        dict(styles.get_style("real_book_1970s_felt_tip")),
        tmp_path / "mrep_cascade.png",
        seed=99,
        page_w=1100,
        page_h=1600,
        clean_paper=True,
        export_train_dir=tmp_path / "train_cascade",
        v47_mrep_inject_prob=1.0,
    )
    assert len(gt_cascade["train_exports"]) >= 3
    for exp_sys in gt_cascade["train_exports"]:
        sys_xml = ET.fromstring(Path(exp_sys["musicxml"]).read_text(encoding="utf-8"))
        first_meas = sys_xml.find("part/measure")
        assert first_meas is not None
        assert first_meas.find(".//measure-repeat") is None

    # 4. ml_export.render_sample deep-copies ParsedScore and syncs hide_empty_staves=False override
    cutaway_score = _make_multistaff_cutaway_score(hide_empty_staves=True)
    st_cut = dict(styles.get_style("beethoven_hurried_autograph"))
    st_cut["bars_per_system"] = 4
    st_cut["hide_empty_staves"] = True
    sample_override_off = ml_export.render_sample(
        cutaway_score,
        st_cut,
        seed=31,
        page_w=1400,
        page_h=2000,
        clean_paper=True,
        include_musicxml=True,
        hide_empty_staves=False,
    )
    assert cutaway_score.hide_empty_staves is True
    active_sys = [s for s in sample_override_off.meta["systems"] if not s["is_blank_prerule"]]
    assert [len(s["staves"]) for s in active_sys] == [4, 4, 4]
    root_s1 = ET.fromstring(sample_override_off.musicxml_systems[1])
    assert len(root_s1.findall("part")) == 4
    assert root_s1.find(".//defaults/appearance") is None or "hide-empty-staves" not in sample_override_off.musicxml_systems[1]
