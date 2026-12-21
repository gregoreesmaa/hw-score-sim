"""Targeted unit tests for Round-2 musescore_compat and renderer fixes."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path

from hw_score_sim.musescore_compat import (
    DynamicEvent,
    FiguredBassEvent,
    HairpinSpan,
    HarmonyEvent,
    MeasureData,
    MidMeasureChange,
    NavigationEvent,
    NoteEvent,
    OttavaSpan,
    ParsedScore,
    PartData,
    PedalSpan,
    RestEvent,
    TrillLineSpan,
    VoltaBracket,
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.renderer import _part_has_active_content, layout_score_pages, render_score_handwritten


def test_mid_measure_dirs_and_attributes_exact_beat_positions_in_v0(tmp_path: Path) -> None:
    # Measure 1: note at beat 0..2, mid-measure clef + dynamic at beat 1.0 (< cursor_div=960),
    # then note at beat 2..4.
    m1 = MeasureData(
        number=1,
        clef="G-2",
        dynamics=[DynamicEvent(beat_offset=1.0, text="sfz", placement="below")],
        mid_changes=[MidMeasureChange(beat_offset=1.0, kind="clef", value="F-4")],
        events=[
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="half", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)]),
            NoteEvent(staff_steps=[2], accidentals=[None], duration_kind="half", beat_offset=2.0, voice=1, pitches_info=[("D", 3, 0)]),
        ],
    )
    # Measure 2: rest/note starts at beat 2.0 (target_div > cursor_div=0),
    # with dynamic at beat 1.0 (dir_div < target_div) and harmony at beat 2.0 (dir_div == target_div).
    m2 = MeasureData(
        number=2,
        clef="F-4",
        dynamics=[DynamicEvent(beat_offset=1.0, text="pp", placement="below")],
        harmonies=[HarmonyEvent(beat_offset=2.0, text="C", root_step="C", kind="major")],
        events=[
            NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="half", beat_offset=2.0, voice=1, pitches_info=[("F", 3, 0)]),
        ],
    )
    score = ParsedScore(
        title="Mid-Measure Exact",
        source_path="synthetic",
        parts=[PartData(name="Solo", staff_index=0, measures=[m1, m2])],
    )
    out_xml = export_score_to_musicxml(score, tmp_path / "mid_exact.musicxml")
    reparsed = parse_score(out_xml)

    pm1 = reparsed.parts[0].measures[0]
    assert len(pm1.dynamics) == 1
    assert abs(pm1.dynamics[0].beat_offset - 1.0) < 1e-3
    assert len(pm1.mid_changes) == 1
    assert pm1.mid_changes[0].kind == "clef"
    assert abs(pm1.mid_changes[0].beat_offset - 1.0) < 1e-3
    assert len(pm1.events) == 2
    assert abs(pm1.events[0].beat_offset - 0.0) < 1e-3
    assert abs(pm1.events[1].beat_offset - 2.0) < 1e-3

    pm2 = reparsed.parts[0].measures[1]
    assert len(pm2.dynamics) == 1
    assert abs(pm2.dynamics[0].beat_offset - 1.0) < 1e-3
    assert len(pm2.harmonies) == 1
    assert abs(pm2.harmonies[0].beat_offset - 2.0) < 1e-3
    assert len(pm2.events) == 1
    assert abs(pm2.events[0].beat_offset - 2.0) < 1e-3


def test_export_explicit_part_indices_not_resliced_by_max_parts(tmp_path: Path) -> None:
    ms = [
        MeasureData(
            number=1,
            events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)])],
        )
    ]
    parts = [
        PartData(name=f"Inst {i + 1}", staff_index=i, measures=list(ms), raw_part_name=f"Inst {i + 1}")
        for i in range(4)
    ]
    score = ParsedScore(title="All 4", source_path="synthetic", parts=parts)
    out_xml = export_score_to_musicxml(
        score,
        tmp_path / "explicit_4.musicxml",
        max_parts=2,
        part_indices=[0, 1, 2, 3],
    )
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert len(root.findall("part")) == 4

    # Braced piano pair kept intact by layout_score_pages(max_parts=1) must export both staves in train MusicXML
    piano_parts = [
        PartData(name="Piano (Staff 1)", staff_index=0, measures=list(ms), brace_group=0, raw_part_name="Piano", source_part_id="P1"),
        PartData(name="Piano (Staff 2)", staff_index=1, measures=list(ms), brace_group=0, raw_part_name="Piano", source_part_id="P1"),
    ]
    piano_score = ParsedScore(title="Piano", source_path="synthetic", parts=piano_parts)
    train_dir = tmp_path / "train_piano"
    gt = render_score_handwritten(
        piano_score,
        "baroque_quill_neat",
        tmp_path / "piano.png",
        seed=5,
        page_w=1650,
        page_h=2200,
        clean_paper=True,
        export_train_dir=train_dir,
        max_parts=1,
    )
    assert len(gt["train_exports"]) == 1
    sys_xml = Path(gt["train_exports"][0]["musicxml"])
    sys_root = ET.fromstring(sys_xml.read_text(encoding="utf-8"))
    assert sys_root.findtext("part/measure/attributes/staves") == "2"


def test_part_has_active_content_extended_fields_and_spans() -> None:
    def _rest_meas(**kwargs) -> MeasureData:
        return MeasureData(
            number=1,
            events=[RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)],
            **kwargs,
        )

    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=[_rest_meas(figured_bass=[FiguredBassEvent(0.0, ["6"])])]), 0, 1
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=[_rest_meas(navigations=[NavigationEvent(0.0, "coda")])]), 0, 1
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=[_rest_meas(mid_changes=[MidMeasureChange(2.0, "clef", "F-4")])]), 0, 1
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=[_rest_meas(inst_change="Horn")]), 0, 1
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=[_rest_meas(volta=VoltaBracket("1.", 0, 0))]), 0, 1
    )

    ms3 = [_rest_meas(), _rest_meas(), _rest_meas()]
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=ms3, hairpins=[HairpinSpan("crescendo", 0, 0.0, 2, 2.0)]), 1, 2
    )
    assert not _part_has_active_content(
        PartData(name="P", staff_index=0, measures=ms3, hairpins=[HairpinSpan("crescendo", 0, 0.0, 0, 3.0)]), 1, 3
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=ms3, ottavas=[OttavaSpan("down", 8, 1, 0.0, 2, 1.0)]), 2, 3
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=ms3, pedals=[PedalSpan("sustain", 0, 0.0, 1, 2.0)]), 1, 2
    )
    assert _part_has_active_content(
        PartData(name="P", staff_index=0, measures=ms3, trill_lines=[TrillLineSpan(0, 0.0, 2, 1.0)]), 1, 2
    )


def test_prerule_fill_page_runs_after_all_measures_on_multistaff_and_min_legible_y_guard() -> None:
    # 4-measure 3-staff score: fits 1 system (~4 bars), then m_cursor >= total_measures.
    # Remaining space fits a single blank prerule staff (< full 3-staff system_h), so prerule_fill_page must still run.
    ms = [
        MeasureData(
            number=m_i + 1,
            events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)])],
        )
        for m_i in range(4)
    ]
    parts = [PartData(name=f"P{i}", staff_index=i, measures=list(ms)) for i in range(3)]
    score = ParsedScore(title="Multi Prerule", source_path="synthetic", parts=parts)
    systems = layout_score_pages(
        score,
        style={"blank_prerule_prob": 1.0, "staff_space_px": 14.0},
        page_w=1650,
        page_h=720,
        rng=random.Random(3),
    )
    active = [s for s in systems if not s.is_blank_prerule]
    blanks = [s for s in systems if s.is_blank_prerule]
    assert len(active) == 1
    assert active[0].measure_end == 4
    assert len(blanks) >= 1

    # Tight vertical space with deep low notes so min_legible_y pushes system 1 past bottom_lim:
    # system 1 must break without overflowing bottom_lim.
    deep_ms = [
        MeasureData(
            number=m_i + 1,
            events=[
                NoteEvent(staff_steps=[-10], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("C", 3, 0)]),
            ],
        )
        for m_i in range(16)
    ]
    deep_score = ParsedScore(
        title="Deep Ledger",
        source_path="synthetic",
        parts=[PartData(name="Solo", staff_index=0, measures=deep_ms)],
    )
    tight_sys = layout_score_pages(
        deep_score,
        style={"staff_space_px": 14.0, "min_system_gap_sp": 4.0, "inter_system_gap_sp": 2.0},
        page_w=1650,
        page_h=560,
        rng=random.Random(11),
    )
    active_t = [s for s in tight_sys if not s.is_blank_prerule]
    assert len(active_t) >= 1
    for s in active_t:
        for st in s.staves:
            assert st.y_center + 2.0 * st.sp <= 560.0


def test_inter_system_blank_staff_respects_prev_bot_ext_and_sp_sys() -> None:
    # Give system 0 very low notes (large prev_bot_ext_sp) and sp_drift_per_system != 0
    ms = []
    for m_i in range(16):
        step = -10 if m_i < 5 else 4
        ms.append(
            MeasureData(
                number=m_i + 1,
                events=[
                    NoteEvent(
                        staff_steps=[step],
                        accidentals=[None],
                        duration_kind="whole",
                        beat_offset=0.0,
                        voice=1,
                        pitches_info=[("C", 3 if step < 0 else 5, 0)],
                    )
                ],
            )
        )
    score = ParsedScore(title="Blank Clearance", source_path="synthetic", parts=[PartData(name="Solo", staff_index=0, measures=ms)])
    systems = layout_score_pages(
        score,
        style={"staff_space_px": 10.0, "inter_system_gap_sp": 4.2, "sp_drift_per_system": 0.05},
        page_w=1650,
        page_h=2200,
        rng=random.Random(7),
        inter_system_blank_prob=1.0,
    )
    assert len(systems) >= 3
    sys0 = systems[0]
    assert not sys0.is_blank_prerule
    assert systems[1].is_blank_prerule
    prev_bot_y = sys0.staves[-1].y_center
    blank_y = systems[1].staves[0].y_center
    # System 0 had deep low notes (prev_bot_ext_sp > 4.2), so blank staff must clear (prev_bot_ext_sp + 2.35)*sp
    assert blank_y >= prev_bot_y + (4.2 + 2.35) * sys0.staves[-1].sp - 1e-3
    assert abs(systems[1].staves[0].sp - sys0.staves[0].sp) < 1e-6


def test_52_part_dense_archival_shrinks_to_fit_avail_h() -> None:
    ms = [
        MeasureData(
            number=m_i + 1,
            events=[NoteEvent(staff_steps=[4], accidentals=[None], duration_kind="whole", beat_offset=0.0, voice=1, pitches_info=[("B", 4, 0)])],
        )
        for m_i in range(8)
    ]
    parts = [PartData(name=f"P{i + 1}", staff_index=i, measures=list(ms)) for i in range(52)]
    score = ParsedScore(title="52-Part Dense Archival", source_path="synthetic", parts=parts)
    page_w, page_h = 1650, 2200
    mt_frac, mb_frac = 0.055, 0.048
    avail_h = float(page_h) * (1.0 - mt_frac - mb_frac)
    systems = layout_score_pages(
        score,
        style={
            "dense_archival": True,
            "margin_top_frac": mt_frac,
            "margin_bottom_frac": mb_frac,
            "render_score_metadata": False,
        },
        page_w=page_w,
        page_h=page_h,
        rng=random.Random(42),
    )
    active = [s for s in systems if not s.is_blank_prerule]
    assert len(active) >= 1
    sys0 = active[0]
    assert len(sys0.staves) == 52
    system_h = (sys0.staves[-1].y_center + 2.0 * sys0.staves[-1].sp) - (sys0.staves[0].y_center - 2.0 * sys0.staves[0].sp)
    assert system_h <= avail_h
    assert sys0.staves[-1].y_center + 2.0 * sys0.staves[-1].sp <= page_h * (1.0 - mb_frac) + 1e-6
