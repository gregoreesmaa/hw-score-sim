"""Tests for Handwritten Stylistic Liberties Wave A-1:

1. Un-gated & diversified non-text conductor/player marks (`manuscript_marks.py`):
   - `eyeglasses_cue` moved to `_draw_non_text_rehearsal_marks` (`allow_non_gt_text=False`)
     with 3 `eyeglasses_style` modes (`simple_oo`, `pupils_and_temples`, `graphite_sketch`).
   - Un-gated non-text `V` breath marks when `allow_non_gt_text=False`.
   - Non-text `conductor_arrow` marks (`downbeat_arrow`, `entrance_arrow`, `clef_warning_arrow`)
     with SafeZoneGuard & contrast-safe blending.
2. Un-gated & diversified bar numbers (`manuscript_marks.py`):
   - `circled` and `pit_every_bar` allowed when `allow_non_gt_text=False`.
   - `measure_number_position` (`above_top`, `below_bottom`, `left_margin_outside_clef`),
     `measure_number_align` (`barline_left`, `bar_center`), and
     `measure_number_frame` (`plain`, `boxed`, `circled`, `underlined`, `parens`).
3. Expanded binder/folder edge hardware (`layout_quirks.py`):
   - `binder_rings_with_donuts`, `torn_punch_holes`, `taped_spine_hinge`,
     and `scotch_tape_edge_repair` (100% margin-only, GT-preserving).
"""

from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim import layout_quirks, manuscript_marks, renderer, stroke_engine, styles


def _make_dummy_systems(
    *,
    x_left: float = 140.0,
    x_right: float = 860.0,
    sp: float = 12.0,
    n_systems: int = 2,
) -> list[renderer.SystemLayout]:
    out: list[renderer.SystemLayout] = []
    bw = (x_right - x_left) / 4.0
    for s_idx in range(n_systems):
        yc = 170.0 + s_idx * 250.0
        bars = [(x_left + i * bw, x_left + (i + 1) * bw) for i in range(4)]
        out.append(
            renderer.SystemLayout(
                system_index=s_idx,
                measure_start=s_idx * 4,
                measure_end=(s_idx + 1) * 4,
                x_left=x_left,
                x_right=x_right,
                bar_x_bounds=bars,
                staves=[
                    renderer.StaffLayout(
                        part_index=0,
                        part_name="P1",
                        brace_group=None,
                        x_left=x_left,
                        x_right=x_right,
                        y_center=yc,
                        sp=sp,
                    )
                ],
                is_blank_prerule=False,
                part_indices=[0],
            )
        )
    return out


def _base_style(**overrides) -> dict:
    st = dict(styles.get_style("beethoven_hurried_autograph"))
    st.update(
        {
            "annotation_persona": "none",
            "overlay_density": 0.0,
            "rehearsal_graphics_density": 0.0,
            "measure_numbers_prob": 0.0,
            "measure_number_style": "none",
            "boxed_bar_num_prob": 0.0,
            "scratch_out_prob": 0.0,
            "in_bar_crossout_prob": 0.0,
            "inline_bar_crossout_prob": 0.0,
            "crossed_out_margin_bar_prob": 0.0,
            "ink_blot_prob": 0.0,
            "quill_test_prob": 0.0,
            "palm_smear_prob": 0.0,
            "dog_ear_prob": 0.0,
            "whiteout_pasteover_prob": 0.0,
            "crossing_markup_prob": 0.0,
            "caret_callout_prob": 0.0,
            "chord_symbols_prob": 0.0,
        }
    )
    st.update(overrides)
    return st


def _assert_safe_from_staves(bbox: list[float], systems: list[renderer.SystemLayout]) -> None:
    guard = manuscript_marks.SafeZoneGuard.from_systems(1000, 700, systems)
    assert not guard.intersects_protected(bbox[0], bbox[1], bbox[2], bbox[3]), (
        f"Mark bbox {bbox} intersects protected staff zone!"
    )


# ---------------------------------------------------------------------------
# 1. Un-gated eyeglasses_cue, breath_mark, and conductor_arrow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eg_style", manuscript_marks.EYEGLASSES_STYLES)
def test_ungated_eyeglasses_cue_styles_when_non_gt_text_disabled(eg_style: str) -> None:
    systems = _make_dummy_systems()
    st = _base_style(eyeglasses_prob=1.0, eyeglasses_style=eg_style)
    canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(101))
    before = canvas.buf.copy()
    marks: list[dict] = []

    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas, systems, st, np.random.default_rng(101), marks,
        clean_paper=True, allow_non_gt_text=False,
    )

    eg_marks = [m for m in marks if m.get("kind") == "eyeglasses_cue"]
    assert len(eg_marks) >= 1, f"Expected eyeglasses_cue for style={eg_style}, got {marks}"
    for m in eg_marks:
        assert m["layer"] == "rehearsal_graphics"
        assert m["substyle"] == eg_style
        assert m["text"] is None
        _assert_safe_from_staves(m["bbox_xyxy"], systems)
    assert float(np.abs(canvas.buf - before).sum()) > 10.0


def test_eyeglasses_styles_are_visually_distinct_and_skipped_in_historical_era() -> None:
    systems = _make_dummy_systems()
    renders: dict[str, np.ndarray] = {}
    for eg_style in manuscript_marks.EYEGLASSES_STYLES:
        st = _base_style(eyeglasses_prob=1.0, eyeglasses_style=eg_style)
        canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(202))
        marks: list[dict] = []
        manuscript_marks.apply_post_notation_manuscript_marks(
            canvas, systems, st, np.random.default_rng(202), marks,
            clean_paper=True, allow_non_gt_text=False,
        )
        renders[eg_style] = canvas.buf.copy()

    assert float(np.abs(renders["simple_oo"] - renders["pupils_and_temples"]).sum()) > 5.0
    assert float(np.abs(renders["simple_oo"] - renders["graphite_sketch"]).sum()) > 5.0
    assert float(np.abs(renders["pupils_and_temples"] - renders["graphite_sketch"]).sum()) > 5.0

    # Historical era / historical_clean must never emit modern eyeglasses_cue
    for flag in ("historical_era", "historical_clean"):
        st_hist = _base_style(rehearsal_graphics_density=0.9, eyeglasses_prob=1.0, **{flag: True})
        canvas_h = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(203))
        marks_h: list[dict] = []
        manuscript_marks.apply_post_notation_manuscript_marks(
            canvas_h, systems, st_hist, np.random.default_rng(203), marks_h,
            clean_paper=True, allow_non_gt_text=False,
        )
        assert not any(m.get("kind") == "eyeglasses_cue" for m in marks_h)


def test_ungated_v_breath_marks_when_non_gt_text_disabled() -> None:
    systems = _make_dummy_systems()

    # Path A: explicit breath_mark_prob
    st_prob = _base_style(breath_mark_prob=1.0)
    c1 = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(301))
    before1 = c1.buf.copy()
    marks1: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        c1, systems, st_prob, np.random.default_rng(301), marks1,
        clean_paper=True, allow_non_gt_text=False,
    )
    bm1 = [m for m in marks1 if m.get("kind") == "breath_mark"]
    assert len(bm1) >= 2
    for m in bm1:
        assert m["layer"] == "rehearsal_graphics"
        assert m["text"] is None
        _assert_safe_from_staves(m["bbox_xyxy"], systems)
    assert float(np.abs(c1.buf - before1).sum()) > 5.0

    # Path B: choral_rehearsal persona with allow_non_gt_text=False still emits non-text V breath marks
    st_choral = _base_style(annotation_persona="choral_rehearsal", overlay_density=0.95)
    c2 = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(302))
    marks2: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        c2, systems, st_choral, np.random.default_rng(302), marks2,
        clean_paper=True, allow_non_gt_text=False,
    )
    bm2 = [m for m in marks2 if m.get("kind") == "breath_mark"]
    assert len(bm2) >= 1
    assert all(m["text"] is None and m["layer"] == "rehearsal_graphics" for m in bm2)


@pytest.mark.parametrize("arrow_kind", manuscript_marks.CONDUCTOR_ARROW_KINDS)
def test_conductor_arrow_marks_safe_and_contrast_preserving(arrow_kind: str) -> None:
    systems = _make_dummy_systems()
    st = _base_style(conductor_arrow_prob=1.0, conductor_arrow_kind=arrow_kind)
    canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(401))
    before = canvas.buf.copy()
    marks: list[dict] = []

    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas, systems, st, np.random.default_rng(401), marks,
        clean_paper=True, allow_non_gt_text=False,
    )

    arrows = [m for m in marks if m.get("kind") == "conductor_arrow"]
    assert len(arrows) >= 1, f"Expected conductor_arrow kind={arrow_kind}, got {marks}"
    for m in arrows:
        assert m["layer"] == "rehearsal_graphics"
        assert m["substyle"] == arrow_kind
        assert m["text"] is None
        _assert_safe_from_staves(m["bbox_xyxy"], systems)
    diff = np.abs(canvas.buf - before)
    assert float(diff.sum()) > 5.0
    # Contrast-safe translucent alpha (<= 0.32) should not slam pixels to pure black/white
    assert float(diff.max()) <= 0.35


# ---------------------------------------------------------------------------
# 2. Un-gated & diversified bar numbers
# ---------------------------------------------------------------------------


def test_bar_numbers_circled_and_pit_every_bar_ungated_when_non_gt_text_false() -> None:
    systems = _make_dummy_systems()

    # circled
    st_c = _base_style(measure_numbers_prob=1.0, measure_number_style="circled")
    c_c = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(501))
    marks_c: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        c_c, systems, st_c, np.random.default_rng(501), marks_c,
        clean_paper=True, allow_non_gt_text=False,
    )
    mn_c = [m for m in marks_c if m.get("layer") == "measure_numbers"]
    assert len(mn_c) == 2
    assert all(m["substyle"] == "circled" and m["frame"] == "circled" for m in mn_c)

    # pit_every_bar
    st_p = _base_style(measure_numbers_prob=1.0, measure_number_style="pit_every_bar")
    c_p = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(502))
    marks_p: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        c_p, systems, st_p, np.random.default_rng(502), marks_p,
        clean_paper=True, allow_non_gt_text=False,
    )
    mn_p = [m for m in marks_p if m.get("layer") == "measure_numbers"]
    assert len(mn_p) == 8  # 2 systems x 4 bars
    assert [m["text"] for m in mn_p] == ["1", "2", "3", "4", "5", "6", "7", "8"]
    assert all(m["substyle"] == "pit_every_bar" for m in mn_p)


@pytest.mark.parametrize("pos", manuscript_marks.MEASURE_NUMBER_POSITIONS)
def test_bar_number_positions(pos: str) -> None:
    systems = _make_dummy_systems(x_left=140.0, x_right=860.0, sp=12.0)
    st = _base_style(
        measure_numbers_prob=1.0,
        measure_number_style="plain",
        measure_number_position=pos,
    )
    canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(510))
    marks: list[dict] = []
    manuscript_marks.apply_post_notation_manuscript_marks(
        canvas, systems, st, np.random.default_rng(510), marks,
        clean_paper=True, allow_non_gt_text=False,
    )
    mnums = [m for m in marks if m.get("layer") == "measure_numbers"]
    assert len(mnums) == 2
    for m, sys_lay in zip(mnums, systems):
        assert m["position"] == pos
        x0, y0, x1, y1 = m["bbox_xyxy"]
        top_st = sys_lay.staves[0]
        bot_st = sys_lay.staves[-1]
        if pos == "above_top":
            assert y1 < top_st.y_center - 2.0 * top_st.sp
        elif pos == "below_bottom":
            assert y0 > bot_st.y_center + 2.0 * bot_st.sp
        elif pos == "left_margin_outside_clef":
            assert x1 < top_st.x_left
            _assert_safe_from_staves(m["bbox_xyxy"], systems)


def test_bar_number_align_barline_left_vs_bar_center() -> None:
    systems = _make_dummy_systems(x_left=140.0, x_right=860.0, sp=12.0)
    xs_by_align: dict[str, float] = {}
    for align in manuscript_marks.MEASURE_NUMBER_ALIGNS:
        st = _base_style(
            measure_numbers_prob=1.0,
            measure_number_style="plain",
            measure_number_align=align,
        )
        canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(520))
        marks: list[dict] = []
        manuscript_marks.apply_post_notation_manuscript_marks(
            canvas, systems, st, np.random.default_rng(520), marks,
            clean_paper=True, allow_non_gt_text=False,
        )
        mnums = [m for m in marks if m.get("layer") == "measure_numbers"]
        assert len(mnums) == 2
        assert all(m["align"] == align for m in mnums)
        xs_by_align[align] = mnums[0]["bbox_xyxy"][0]

    # bar_center should sit clearly to the right of barline_left
    assert xs_by_align["bar_center"] > xs_by_align["barline_left"] + 40.0


def test_bar_number_frames_render_distinctly() -> None:
    systems = _make_dummy_systems()
    renders: dict[str, np.ndarray] = {}
    for frame in manuscript_marks.MEASURE_NUMBER_FRAMES:
        st = _base_style(
            measure_numbers_prob=1.0,
            measure_number_style="plain",
            measure_number_frame=frame,
        )
        canvas = stroke_engine.StrokeCanvas(1000, 700, (0.96, 0.95, 0.92), rng=np.random.default_rng(530))
        marks: list[dict] = []
        manuscript_marks.apply_post_notation_manuscript_marks(
            canvas, systems, st, np.random.default_rng(530), marks,
            clean_paper=True, allow_non_gt_text=False,
        )
        mnums = [m for m in marks if m.get("layer") == "measure_numbers"]
        assert len(mnums) == 2
        assert all(m["frame"] == frame for m in mnums)
        renders[frame] = canvas.buf.copy()

    # Every framed variant must differ visibly from plain
    for frame in ("boxed", "circled", "underlined", "parens"):
        assert float(np.abs(renders[frame] - renders["plain"]).sum()) > 5.0
    assert float(np.abs(renders["parens"] - renders["circled"]).sum()) > 5.0
    assert float(np.abs(renders["boxed"] - renders["underlined"]).sum()) > 5.0


# ---------------------------------------------------------------------------
# 3. Expanded binder/folder edge hardware (layout_quirks.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "binding_mode",
    [
        "binder_rings_with_donuts",
        "torn_punch_holes",
        "taped_spine_hinge",
        "scotch_tape_edge_repair",
    ],
)
def test_expanded_binder_hardware_margin_only_and_gt_preserving(binding_mode: str) -> None:
    assert binding_mode in layout_quirks.PAPER_BINDING_MODES
    w, h = 800, 1000
    base_style = {
        "paper_type": "bright_white",
        "paper_rgb": (0.965, 0.960, 0.950),
        "paper_grain": 0.04,
        "paper_mottle": 0.03,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
        "paper_binding_mode": "none",
    }
    base_img = layout_quirks.make_manuscript_paper(w, h, base_style, np.random.default_rng(777))

    hw_style = dict(base_style, paper_binding_mode=binding_mode)
    hw_img = layout_quirks.make_manuscript_paper(w, h, hw_style, np.random.default_rng(777))

    assert hw_img.shape == (h, w, 3)
    assert np.all(np.isfinite(hw_img))
    assert float(hw_img.min()) >= 0.0 and float(hw_img.max()) <= 1.0

    # Must visibly modify the outer margin band
    total_diff = float(np.abs(hw_img - base_img).sum())
    assert total_diff > 50.0, f"Expected visible margin hardware for {binding_mode}, diff={total_diff}"

    # Interior notation zone [8%..92%] MUST be 100% untouched (bit-identical to none)
    iy0, iy1 = int(h * 0.08), int(h * 0.92)
    ix0, ix1 = int(w * 0.08), int(w * 0.92)
    interior_diff = float(np.abs(hw_img[iy0:iy1, ix0:ix1] - base_img[iy0:iy1, ix0:ix1]).max())
    assert interior_diff == 0.0, (
        f"Binding mode {binding_mode} leaked into notation interior: max_diff={interior_diff}"
    )
