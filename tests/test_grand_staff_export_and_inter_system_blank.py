"""Tests for grand-staff MusicXML re-merge, atomic hide_empty_staves, and inter_system_blank_prob."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from hw_score_sim.musescore_compat import (
    DynamicEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RestEvent,
    export_score_to_musicxml,
    parse_score,
)
from hw_score_sim.renderer import layout_score_pages, render_score_handwritten


def _make_voice_and_piano_score(*, lh_empty_from_bar: int = 99) -> ParsedScore:
    n_bars = 8
    voice_measures = []
    rh_measures = []
    lh_measures = []
    for m_i in range(n_bars):
        voice_measures.append(
            MeasureData(
                number=m_i + 1,
                clef="G-2",
                key_fifths=1,
                time_sig=(4, 4),
                barline="final" if m_i == n_bars - 1 else "single",
                events=[
                    NoteEvent(
                        staff_steps=[4],
                        accidentals=[None],
                        duration_kind="whole",
                        beat_offset=0.0,
                        voice=1,
                        pitches_info=[("B", 4, 0)],
                    )
                ],
            )
        )
        rh_measures.append(
            MeasureData(
                number=m_i + 1,
                clef="G-2",
                key_fifths=1,
                time_sig=(4, 4),
                barline="final" if m_i == n_bars - 1 else "single",
                dynamics=[DynamicEvent(beat_offset=0.0, text="mf", placement="below")] if m_i == 0 else [],
                events=[
                    NoteEvent(
                        staff_steps=[2],
                        accidentals=[None],
                        duration_kind="half",
                        beat_offset=0.0,
                        voice=1,
                        pitches_info=[("G", 4, 0)],
                    ),
                    NoteEvent(
                        staff_steps=[4],
                        accidentals=[None],
                        duration_kind="half",
                        beat_offset=2.0,
                        voice=1,
                        pitches_info=[("B", 4, 0)],
                    ),
                ],
            )
        )
        if m_i >= lh_empty_from_bar:
            lh_evs = [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]
        else:
            lh_evs = [
                NoteEvent(
                    staff_steps=[2],
                    accidentals=[None],
                    duration_kind="whole",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("B", 2, 0)],
                )
            ]
        lh_measures.append(
            MeasureData(
                number=m_i + 1,
                clef="F-4",
                key_fifths=1,
                time_sig=(4, 4),
                barline="final" if m_i == n_bars - 1 else "single",
                events=lh_evs,
            )
        )

    parts = [
        PartData(
            name="Voice",
            staff_index=0,
            measures=voice_measures,
            brace_group=None,
            raw_part_name="Voice",
        ),
        PartData(
            name="Piano (Staff 1)",
            staff_index=1,
            measures=rh_measures,
            brace_group=0,
            raw_part_name="Piano",
        ),
        PartData(
            name="Piano (Staff 2)",
            staff_index=2,
            measures=lh_measures,
            brace_group=0,
            raw_part_name="Piano",
        ),
    ]
    return ParsedScore(title="Voice & Piano", source_path="synthetic", parts=parts, hide_empty_staves=True)


def test_export_remerges_braced_grand_staff_into_single_multistaff_part(tmp_path: Path) -> None:
    score = _make_voice_and_piano_score()
    out_xml = export_score_to_musicxml(score, tmp_path / "merged.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))

    score_parts = root.findall("part-list/score-part")
    assert len(score_parts) == 2
    assert [sp.findtext("part-name") for sp in score_parts] == ["Voice", "Piano"]

    parts = root.findall("part")
    assert len(parts) == 2
    piano_part = parts[1]
    m1 = piano_part.find("measure")
    assert m1 is not None
    assert m1.findtext("attributes/staves") == "2"
    clefs = m1.findall("attributes/clef")
    assert [(c.attrib.get("number"), c.findtext("sign"), c.findtext("line")) for c in clefs] == [
        ("1", "G", "2"),
        ("2", "F", "4"),
    ]
    notes = m1.findall("note")
    assert [n.findtext("staff") for n in notes] == ["1", "1", "2"]
    assert [n.findtext("voice") for n in notes] == ["1", "1", "5"]

    # Round-trip parse recovers 3 PartData staves with preserved brace_group and raw_part_name
    reparsed = parse_score(out_xml)
    assert len(reparsed.parts) == 3
    assert reparsed.parts[0].raw_part_name == "Voice"
    assert reparsed.parts[1].raw_part_name == "Piano"
    assert reparsed.parts[2].raw_part_name == "Piano"
    assert reparsed.parts[1].brace_group is not None
    assert reparsed.parts[1].brace_group == reparsed.parts[2].brace_group
    assert [d.text for d in reparsed.parts[1].measures[0].dynamics] == ["mf"]
    assert reparsed.parts[2].measures[0].clef == "F-4"


def test_export_does_not_merge_distinct_raw_part_names_in_brace_group(tmp_path: Path) -> None:
    base = _make_voice_and_piano_score()
    # Two distinct instruments sharing a brace_group must stay 2 separate <score-part>s
    base.parts[1].raw_part_name = "Violin I"
    base.parts[1].name = "Violin I"
    base.parts[2].raw_part_name = "Violin II"
    base.parts[2].name = "Violin II"

    out_xml = export_score_to_musicxml(base, tmp_path / "distinct.musicxml")
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    score_parts = root.findall("part-list/score-part")
    assert len(score_parts) == 3
    assert [sp.findtext("part-name") for sp in score_parts] == ["Voice", "Violin I", "Violin II"]
    assert len(root.findall("part")) == 3


def test_hide_empty_staves_keeps_braced_grand_staff_pair_atomic(tmp_path: Path) -> None:
    # Piano LH is empty on measures >= 4 (system 2), while Piano RH remains active.
    score = _make_voice_and_piano_score(lh_empty_from_bar=4)
    systems = layout_score_pages(score, page_w=1650, page_h=2200)
    active = [s for s in systems if not s.is_blank_prerule]
    assert len(active) >= 2
    for sys_lay in active:
        p_idxs = [st.part_index for st in sys_lay.staves]
        assert 1 in p_idxs and 2 in p_idxs, f"Braced grand-staff split under hide_empty_staves: {p_idxs}"

    # Verify per-system MusicXML export for system 2 stays a single 2-staff Piano <part>
    sys2_xml = export_score_to_musicxml(
        score,
        tmp_path / "sys2.musicxml",
        measure_range=(active[1].measure_start, active[1].measure_end),
        part_indices=active[1].part_indices,
    )
    root = ET.fromstring(sys2_xml.read_text(encoding="utf-8"))
    assert [sp.findtext("part-name") for sp in root.findall("part-list/score-part")] == ["Voice", "Piano"]
    assert root.findall("part")[1].findtext("measure/attributes/staves") == "2"


def test_inter_system_blank_prob_draws_separator_staves_with_clean_nonblank_gt(tmp_path: Path) -> None:
    # Build a 20-measure single-staff score so multiple active systems fit on page 1
    measures = [
        MeasureData(
            number=m_i + 1,
            clef="G-2",
            key_fifths=0,
            time_sig=(4, 4),
            barline="final" if m_i == 19 else "single",
            events=[
                NoteEvent(
                    staff_steps=[2 + (m_i % 5)],
                    accidentals=[None],
                    duration_kind="half",
                    beat_offset=0.0,
                    voice=1,
                    pitches_info=[("G", 4, 0)],
                ),
                NoteEvent(
                    staff_steps=[4],
                    accidentals=[None],
                    duration_kind="half",
                    beat_offset=2.0,
                    voice=1,
                    pitches_info=[("B", 4, 0)],
                ),
            ],
        )
        for m_i in range(20)
    ]
    score = ParsedScore(
        title="Lindaraja Study",
        source_path="synthetic",
        parts=[PartData(name="Solo", staff_index=0, measures=measures, raw_part_name="Solo")],
    )

    out_off = tmp_path / "no_sep.png"
    gt_off = render_score_handwritten(
        score,
        "baroque_quill_neat",
        out_off,
        seed=17,
        page_w=1650,
        page_h=2200,
        clean_paper=True,
        inter_system_blank_prob=0.0,
    )
    assert gt_off["n_blank_prerule_staves"] == 0
    assert all(not s["is_blank_prerule"] for s in gt_off["systems"])

    out_on = tmp_path / "with_sep.png"
    train_dir = tmp_path / "train_exp"
    gt_on = render_score_handwritten(
        score,
        "baroque_quill_neat",
        out_on,
        seed=17,
        page_w=1650,
        page_h=2200,
        clean_paper=True,
        export_train_dir=train_dir,
        inter_system_blank_prob=1.0,
    )
    assert gt_on["n_blank_prerule_staves"] > 0
    active_idxs = [i for i, s in enumerate(gt_on["systems"]) if not s["is_blank_prerule"]]
    blank_idxs = [i for i, s in enumerate(gt_on["systems"]) if s["is_blank_prerule"]]
    assert len(active_idxs) >= 2
    assert len(blank_idxs) >= 1
    # Separator staves sit strictly between active systems
    assert all(active_idxs[0] < bi < active_idxs[-1] for bi in blank_idxs)
    # Nonblank GT stays 100% clean (all measures covered, zero blank staves)
    nonblank = [s for s in gt_on["systems"] if not s["is_blank_prerule"]]
    assert all(s["measure_end"] > s["measure_start"] for s in nonblank)
    assert all(not st["is_blank_prerule"] for s in nonblank for st in s["staves"])
    # Training exports never include blank separator staves
    assert len(gt_on["train_exports"]) == len(nonblank)
