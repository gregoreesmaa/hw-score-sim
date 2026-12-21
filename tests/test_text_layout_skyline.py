"""Comprehensive unit tests for hw_score_sim.text_layout."""

from __future__ import annotations

import pytest

from hw_score_sim.musescore_compat import ParsedScore, ScoreCredit
from hw_score_sim.text_layout import (
    LyricSyllableSpan,
    PageMetadataPlacement,
    StaffSkyline,
    compute_centered_hyphen_x,
    compute_header_footer_layout,
    compute_lyric_hyphens_by_verse,
    compute_system_lyric_baselines,
)


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    return (
        a[2] > b[0] + tol
        and a[0] < b[2] - tol
        and a[3] > b[1] + tol
        and a[1] < b[3] - tol
    )


# ---------------------------------------------------------------------------
# 1. StaffSkyline tests
# ---------------------------------------------------------------------------


def test_skyline_empty_returns_base_and_reserves() -> None:
    sky = StaffSkyline()
    y_bot = sky.place_above(10.0, 50.0, height=14.0, base_y_bottom=100.0)
    assert y_bot == pytest.approx(100.0)
    assert len(sky.boxes) == 1
    assert sky.boxes[0].y_top == pytest.approx(86.0)
    assert sky.boxes[0].y_bot == pytest.approx(100.0)

    sky_b = StaffSkyline()
    y_top = sky_b.place_below(10.0, 50.0, height=14.0, base_y_top=200.0)
    assert y_top == pytest.approx(200.0)
    assert len(sky_b.boxes) == 1
    assert sky_b.boxes[0].y_top == pytest.approx(200.0)
    assert sky_b.boxes[0].y_bot == pytest.approx(214.0)


def test_skyline_place_above_avoids_reserved_note_and_stacks() -> None:
    sky = StaffSkyline()
    # High stem/beam occupying x=[40, 80], y=[90, 140]
    sky.reserve(40.0, 80.0, 90.0, 140.0)

    # Disjoint X outside pad=2.0 -> stays at base_y_bottom
    y_far = sky.place_above(100.0, 130.0, height=12.0, base_y_bottom=120.0, pad=2.0)
    assert y_far == pytest.approx(120.0)

    # Overlapping X within pad=2.0 -> moves above y_top=90.0
    y_near = sky.place_above(81.5, 110.0, height=15.0, base_y_bottom=120.0, pad=2.0)
    assert y_near <= 90.0
    assert y_near == pytest.approx(90.0)

    # Second placement overlapping the first placed box -> stacks above y_near - 15 = 75.0
    y_stack = sky.place_above(75.0, 95.0, height=10.0, base_y_bottom=120.0, pad=2.0)
    assert y_stack <= 75.0
    assert y_stack == pytest.approx(75.0)

    # Verify all placed boxes are pairwise non-overlapping
    boxes = [(b.x0, b.y_top, b.x1, b.y_bot) for b in sky.boxes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not _boxes_overlap(boxes[i], boxes[j])


def test_skyline_place_above_finds_gap_between_reserved_boxes() -> None:
    sky = StaffSkyline()
    # Upper obstacle y=[10, 40], lower obstacle y=[80, 130]
    sky.reserve(20.0, 60.0, 10.0, 40.0)
    sky.reserve(20.0, 60.0, 80.0, 130.0)

    # Height=25 fits inside [55, 80] right above the lower obstacle without hitting [10, 40]
    y_fit = sky.place_above(25.0, 55.0, height=25.0, base_y_bottom=110.0, pad=2.0)
    assert y_fit == pytest.approx(80.0)

    # Larger height=45 cannot fit in [40, 80] (only 40px gap), so must clear above y=10.0?
    # Wait: [40, 80] has 40px; height=45 overlaps [10, 40] at y_bot=80 -> jumps to y_bot=10?
    # With min_y=0.0, y_bot - 45 < 0 clamps to min_y + 45 = 45 (best clamp), unless min_y=-100.
    y_tall = sky.place_above(25.0, 55.0, height=45.0, base_y_bottom=110.0, pad=2.0, min_y=-100.0)
    assert y_tall == pytest.approx(10.0)


def test_skyline_place_below_avoids_chords_and_respects_max_y() -> None:
    sky = StaffSkyline()
    # Low beam + articulation occupying [200, 260]
    sky.reserve(50.0, 90.0, 200.0, 260.0)
    # Gap from 260 to 300, then another obstacle at [300, 340]
    sky.reserve(40.0, 100.0, 300.0, 340.0)

    # Height=20 fits in [260, 280]
    y1 = sky.place_below(55.0, 85.0, height=20.0, base_y_top=220.0, pad=2.0)
    assert y1 == pytest.approx(260.0)

    # Height=30 doesn't fit in remaining [280, 300] (20px), jumps below 340
    y2 = sky.place_below(55.0, 85.0, height=30.0, base_y_top=220.0, pad=2.0, max_y=500.0)
    assert y2 == pytest.approx(340.0)

    # Clamp to max_y when crowded
    y_clamped = sky.place_below(55.0, 85.0, height=40.0, base_y_top=220.0, pad=2.0, max_y=390.0)
    assert y_clamped + 40.0 == pytest.approx(390.0)


def test_skyline_normalizes_inverted_coords_and_clears() -> None:
    sky = StaffSkyline()
    box = sky.reserve(80.0, 40.0, 150.0, 100.0)
    assert (box.x0, box.x1, box.y_top, box.y_bot) == (40.0, 80.0, 100.0, 150.0)
    assert sky.overlaps(50.0, 60.0, 110.0, 120.0)
    assert not sky.overlaps(85.0, 95.0, 110.0, 120.0)

    sky.clear()
    assert len(sky.boxes) == 0
    assert not sky.overlaps(50.0, 60.0, 110.0, 120.0)


# ---------------------------------------------------------------------------
# 2. PageMetadataPlacement & compute_header_footer_layout tests
# ---------------------------------------------------------------------------


def test_header_footer_layout_page0_all_roles_and_margins() -> None:
    score = ParsedScore(
        title="Symphony No. 5",
        source_path="sym5.musicxml",
        work_title="Symphony No. 5",
        work_number="Op. 67",
        movement_title="I. Allegro con brio",
        creators=[
            ("composer", "Ludwig van Beethoven"),
            ("arranger", "Franz Liszt"),
            ("lyricist", "Johann Wolfgang von Goethe"),
        ],
        rights=["Copyright © 1808 Breitkopf & Härtel"],
    )

    placements, req_top, req_bot = compute_header_footer_layout(
        score,
        page_w=1654.0,
        page_h=2339.0,
        sp=12.0,
        page_index=0,
        total_pages=3,
    )

    by_role = {}
    for p in placements:
        by_role.setdefault(p.role, []).append(p)

    assert "title" in by_role
    assert by_role["title"][0].prose_class == "title_header"
    assert by_role["title"][0].align == "center"
    assert by_role["title"][0].x == pytest.approx(1654.0 * 0.5)
    assert by_role["title"][0].text == "Symphony No. 5"

    assert "subtitle" in by_role
    assert by_role["subtitle"][0].prose_class == "subtitle"
    assert by_role["subtitle"][0].align == "center"
    assert "Op. 67" in by_role["subtitle"][0].text
    assert "I. Allegro con brio" in by_role["subtitle"][0].text
    assert by_role["subtitle"][0].y > by_role["title"][0].y

    assert "composer" in by_role
    assert by_role["composer"][0].prose_class == "composer_credit"
    assert by_role["composer"][0].align == "right"
    assert "arranger" in by_role
    assert by_role["arranger"][0].prose_class == "composer_credit"
    assert by_role["arranger"][0].align == "right"

    assert "lyricist" in by_role
    assert by_role["lyricist"][0].prose_class == "lyricist_arranger"
    assert by_role["lyricist"][0].align == "left"

    assert "copyright" in by_role
    assert by_role["copyright"][0].prose_class == "copyright_footer"
    assert by_role["copyright"][0].align == "center"
    assert by_role["copyright"][0].y > 2000.0

    assert "page_number" in by_role
    assert by_role["page_number"][0].prose_class == "page_number"
    assert by_role["page_number"][0].text == "1"

    # Zero bounding-box overlaps among all metadata items
    for i in range(len(placements)):
        b_i = placements[i].bbox
        assert 0.0 <= b_i[0] < b_i[2] <= 1654.0
        assert 0.0 <= b_i[1] < b_i[3] <= 2339.0
        for j in range(i + 1, len(placements)):
            assert not _boxes_overlap(b_i, placements[j].bbox), (
                f"Overlap between {placements[i]} and {placements[j]}"
            )

    # Required margins strictly clear all headers and footers
    for p in placements:
        _, y0, _, y1 = p.bbox
        if y1 < 2339.0 * 0.5:
            assert y1 < req_top
        else:
            assert y0 > 2339.0 - req_bot


def test_header_footer_layout_long_creators_never_overlap() -> None:
    score = ParsedScore(
        title="Missa Solemnis",
        source_path="missa.musicxml",
        work_title="Missa Solemnis",
        creators=[
            ("composer", "Very Long Composer Name With Many Words And Honorifics"),
            ("lyricist", "Very Long Lyricist Name Also Spanning Across The Center"),
        ],
    )
    placements, req_top, _ = compute_header_footer_layout(
        score, page_w=900.0, page_h=1400.0, sp=12.0, page_index=0, total_pages=1
    )
    assert len(placements) == 3
    for i in range(len(placements)):
        for j in range(i + 1, len(placements)):
            assert not _boxes_overlap(placements[i].bbox, placements[j].bbox)
    assert max(p.bbox[3] for p in placements) < req_top


def test_header_footer_layout_single_page_vs_multipage_pages() -> None:
    score = ParsedScore(
        title="Etude",
        source_path="etude.musicxml",
        work_title="Etude",
        credits=[ScoreCredit(text="Dedicated to Clara", credit_type="subtitle", page=1)],
    )

    # Single page: no page_number emitted
    p0_single, _, _ = compute_header_footer_layout(
        score, page_w=1200.0, page_h=1600.0, sp=10.0, page_index=0, total_pages=1
    )
    assert not any(p.role == "page_number" for p in p0_single)
    assert any(p.role == "subtitle" and p.text == "Dedicated to Clara" for p in p0_single)

    # Page 2 (page_index=1) of 3: no title block, page number "2" in top-left corner
    p1_multi, req_top_p1, req_bot_p1 = compute_header_footer_layout(
        score, page_w=1200.0, page_h=1600.0, sp=10.0, page_index=1, total_pages=3
    )
    assert not any(p.role in ("title", "subtitle", "composer") for p in p1_multi)
    pg_nums = [p for p in p1_multi if p.role == "page_number"]
    assert len(pg_nums) == 1
    assert pg_nums[0].text == "2"
    assert pg_nums[0].align == "left"
    assert pg_nums[0].bbox[3] < req_top_p1
    assert req_bot_p1 >= 24.0

    # Page 3 (page_index=2) of 3: page number "3" in top-right corner
    p2_multi, _, _ = compute_header_footer_layout(
        score, page_w=1200.0, page_h=1600.0, sp=10.0, page_index=2, total_pages=3
    )
    pg_nums_3 = [p for p in p2_multi if p.role == "page_number"]
    assert len(pg_nums_3) == 1
    assert pg_nums_3[0].text == "3"
    assert pg_nums_3[0].align == "right"


def test_header_footer_deduplicates_movement_equal_to_title() -> None:
    score = ParsedScore(
        title="Prelude",
        source_path="prelude.musicxml",
        work_title=None,
        movement_title="Prelude",
    )
    placements, _, _ = compute_header_footer_layout(
        score, page_w=1200.0, page_h=1600.0, sp=10.0, page_index=0, total_pages=1
    )
    titles = [p for p in placements if p.role == "title"]
    subs = [p for p in placements if p.role == "subtitle"]
    assert len(titles) == 1 and titles[0].text == "Prelude"
    assert len(subs) == 0


# ---------------------------------------------------------------------------
# 3. Lyric baselines & centered hyphen X tests
# ---------------------------------------------------------------------------


def test_system_lyric_baselines_flat_and_cleared() -> None:
    # Case A: high notes, staff floor dominates (staff_y_center + 4.25 * sp)
    sp = 10.0
    yc = 200.0
    b_high = compute_system_lyric_baselines(
        staff_y_center=yc,
        sp=sp,
        lowest_note_stem_y=210.0,
        num_verses=2,
    )
    assert set(b_high.keys()) == {1, 2}
    assert b_high[1] == pytest.approx(242.5)
    assert b_high[2] == pytest.approx(242.5 + 13.5)

    # Case B: low ledger/stem extends to 250.0 -> pushes entire verse 1 & 2 down uniformly
    b_low = compute_system_lyric_baselines(
        staff_y_center=yc,
        sp=sp,
        lowest_note_stem_y=250.0,
        num_verses=2,
    )
    assert b_low[1] == pytest.approx(250.0 + 11.5)
    assert b_low[2] == pytest.approx(b_low[1] + 13.5)

    # Sparse verse indices (e.g. verses 1 and 3) pack cleanly without blank row
    b_sparse = compute_system_lyric_baselines(
        staff_y_center=yc,
        sp=sp,
        lowest_note_stem_y=210.0,
        verse_indices=[3, 1],
    )
    assert b_sparse[1] == pytest.approx(242.5)
    assert b_sparse[3] == pytest.approx(242.5 + 13.5)

    assert compute_system_lyric_baselines(yc, sp, 210.0, num_verses=0) == {}


def test_centered_hyphen_x_single_and_multiverse() -> None:
    syllables = [
        # Verse 1: "Hal-le-lu-jah" + standalone "A-men"
        LyricSyllableSpan(100.0, 120.0, "begin", verse=1, text="Hal"),
        LyricSyllableSpan(160.0, 174.0, "middle", verse=1, text="le"),
        LyricSyllableSpan(214.0, 228.0, "middle", verse=1, text="lu"),
        LyricSyllableSpan(268.0, 290.0, "end", verse=1, text="jah"),
        LyricSyllableSpan(310.0, 330.0, "single", verse=1, text="Oh"),
        LyricSyllableSpan(360.0, 372.0, "begin", verse=1, text="A"),
        LyricSyllableSpan(412.0, 440.0, "end", verse=1, text="men"),
    ]
    xs = compute_centered_hyphen_x(syllables)
    assert xs == pytest.approx([140.0, 194.0, 248.0, 392.0])

    # Multi-verse dicts/tuples do not cross-pair across verses
    multi = [
        (1, 100.0, 120.0, "begin"),
        (2, 130.0, 150.0, "end"),  # verse 2 'end' must NOT pair with verse 1 'begin'
        (1, 180.0, 200.0, "end"),
        (2, 160.0, 175.0, "begin"),
        (2, 215.0, 235.0, "end"),
    ]
    by_v = compute_lyric_hyphens_by_verse(multi)
    assert by_v[1] == pytest.approx([150.0])
    assert by_v[2] == pytest.approx([195.0])
    assert compute_centered_hyphen_x(multi) == pytest.approx([150.0, 195.0])


def test_centered_hyphen_x_skips_invalid_transitions_and_supports_long_span() -> None:
    sylls = [
        {"x_start": 100.0, "x_end": 120.0, "syllabic": "begin"},
        {"x_start": 150.0, "x_end": 170.0, "syllabic": "single"},  # invalid pair
        {"x_start": 200.0, "x_end": 220.0, "syllabic": "begin"},
        {"x_start": 218.0, "x_end": 240.0, "syllabic": "end"},  # negative gap -> skipped
        {"x_start": 260.0, "x_end": 280.0, "syllabic": "begin"},
        {"x_start": 400.0, "x_end": 420.0, "syllabic": "end"},  # gap=120 -> 3 evenly spaced
    ]
    xs = compute_centered_hyphen_x(sylls, max_single_gap_px=50.0)
    # gap=120, count = int(120 // 50) + 1 = 3 -> 280 + 30, 60, 90
    assert xs == pytest.approx([310.0, 340.0, 370.0])
