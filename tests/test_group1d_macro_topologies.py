"""Group 1D macro-topologies: blank rastrum staves, zero-gap quartet paper, deleted bars, ink occupancy."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import macro_topologies as mt
from hw_score_sim.musescore_compat import MeasureData, NoteEvent, ParsedScore, PartData, TieSlurSpan
from hw_score_sim.renderer import layout_score_pages, render_score_handwritten
from hw_score_sim.stroke_engine import StrokeCanvas

STYLE = "baroque_quill_neat"


def _note(step: int = 4, beat: float = 0.0) -> NoteEvent:
    return NoteEvent(
        staff_steps=[step],
        accidentals=[None],
        duration_kind="whole",
        beat_offset=beat,
        voice=1,
        pitches_info=[("B", 4, 0)],
    )


def _score(n_parts: int = 4, n_bars: int = 16) -> ParsedScore:
    parts = []
    for p_i in range(n_parts):
        ms = []
        for m_i in range(n_bars):
            ms.append(
                MeasureData(
                    number=m_i + 1,
                    clef="G-2",
                    key_fifths=0,
                    time_sig=(4, 4),
                    barline="final" if m_i == n_bars - 1 else "single",
                    events=[_note(2 + (m_i + p_i) % 5)],
                )
            )
        parts.append(PartData(name=f"Part{p_i + 1}", staff_index=p_i, measures=ms, raw_part_name=f"Part{p_i + 1}"))
    return ParsedScore(title="g1d", source_path="synthetic", parts=parts)


def _render(tmp_path: Path, name: str, score: ParsedScore, seed: int = 7, **kw):
    out = tmp_path / f"{name}.png"
    gt = render_score_handwritten(score, STYLE, out, seed=seed, page_w=1240, page_h=1754, clean_paper=True, **kw)
    return gt, out


# ---------------------------------------------------------------------------
# Sampler: determinism, declared distributions, provenance
# ---------------------------------------------------------------------------


def test_sampler_deterministic_and_in_declared_ranges():
    seen = set()
    for seed in range(200):
        a_style, a_prov = mt.sample_group1d_topology(seed)
        b_style, b_prov = mt.sample_group1d_topology(seed)
        assert a_style == b_style and a_prov == b_prov
        topo = a_prov["topology"]
        seen.add(topo)
        d = mt.DECLARED_DISTRIBUTIONS[topo]
        for k, v in a_style.items():
            spec = d.get(k)
            if isinstance(spec, tuple) and spec[0] == "uniform_int":
                assert spec[1] <= v <= spec[2]
            elif isinstance(spec, tuple) and spec[0] == "uniform":
                assert spec[1] - 1e-4 <= v <= spec[2] + 1e-4
        assert a_prov["generator"] == mt.GROUP1D_VERSION
        json.dumps(a_prov)
    assert seen == set(mt.TOPOLOGIES)


def test_sampler_unknown_topology_rejected():
    with pytest.raises(ValueError):
        mt.sample_group1d_topology(1, "nope")


def test_sampler_independent_of_call_history():
    mt.sample_group1d_topology(5)
    mt.sample_group1d_topology(6)
    assert mt.sample_group1d_topology(9) == mt.sample_group1d_topology(9)


# ---------------------------------------------------------------------------
# Deleted-bar decoys
# ---------------------------------------------------------------------------


def test_decoy_insert_does_not_mutate_and_shifts_spans():
    score = _score(2, 8)
    score.parts[0].slurs.append(
        TieSlurSpan(kind="slur", span_id=1, voice=1, start_measure=1, start_event_idx=0, start_step=2,
                    end_measure=2, end_event_idx=0, end_step=3)
    )
    before = copy.deepcopy(score)
    cands = mt.deleted_bar_candidates(score)
    assert 2 not in cands  # slur (1 -> 2) straddles the (1, 2) boundary
    assert 1 in cands and 3 in cands
    out = mt.insert_deleted_bar_decoys(score, [3, 5])
    assert score == before
    assert out.num_measures == 10
    assert mt.rendered_decoy_indices([3, 5]) == [3, 6]
    assert [m.events[0].staff_steps for m in out.parts[0].measures][3] == [m.events[0].staff_steps for m in score.parts[0].measures][3]
    # span before the insertion point is untouched
    assert (out.parts[0].slurs[0].start_measure, out.parts[0].slurs[0].end_measure) == (1, 2)
    # GT mapping: rendered bars after the decoys map back to the original index
    dec = mt.rendered_decoy_indices([3, 5])
    orig_of_rendered = [mt.gt_measure_index(r, dec) for r in range(10) if r not in dec]
    assert orig_of_rendered == list(range(8))


def test_decoy_never_copies_structural_bars():
    score = _score(2, 8)
    score.parts[1].measures[4].key_change = True
    score.parts[0].measures[5].multi_bar_rest = 2
    c = mt.deleted_bar_candidates(score)
    assert 4 not in c and 5 not in c and 0 not in c


def test_is_mid_system():
    assert not mt.is_mid_system(0, 4)
    assert mt.is_mid_system(1, 4) and mt.is_mid_system(2, 4)
    assert not mt.is_mid_system(3, 4)
    assert not mt.is_mid_system(1, 2)


@pytest.mark.parametrize("arch", mt.CROSS_OUT_ARCHETYPES)
def test_cross_out_polylines_inside_bbox(arch):
    rng = np.random.default_rng(0)
    for pl in mt.cross_out_polylines(arch, 100.0, 200.0, 50.0, 150.0, rng):
        assert pl.ndim == 2 and pl.shape[1] == 2 and len(pl) >= 2
        assert pl[:, 0].min() > 80 and pl[:, 0].max() < 220
        assert pl[:, 1].min() > 45 and pl[:, 1].max() < 155


# ---------------------------------------------------------------------------
# Layout: interleaved blank rastrum staves
# ---------------------------------------------------------------------------


def test_intra_system_blank_staves_interleaved_and_zero_gt():
    score = _score(3, 8)
    style = {"intra_system_blank_count": 2}
    import random

    systems = layout_score_pages(score, page_w=1240, page_h=1754, style=dict(style), rng=random.Random(3))
    active = [s for s in systems if not s.is_blank_prerule]
    blanks = [s for s in systems if s.intra_system_blank_of is not None]
    assert active and blanks
    for b in blanks:
        host = next(s for s in active if s.system_index == b.intra_system_blank_of)
        ys = [st.y_center for st in host.staves]
        assert min(ys) < b.staves[0].y_center < max(ys)
        assert b.is_blank_prerule and b.measure_end == b.measure_start == 0
    # every active system still carries exactly the 3 real parts (blank staves are not parts)
    assert all(s.part_indices == [0, 1, 2] for s in active)
    # no overlap between any two staves on the page
    all_y = sorted(st.y_center for s in systems for st in s.staves)
    assert all(b - a > 3.5 * 8.0 for a, b in zip(all_y, all_y[1:]))


def test_default_layout_unchanged_when_group1d_off():
    import random

    score = _score(2, 8)
    a = layout_score_pages(score, page_w=1240, page_h=1754, style={}, rng=random.Random(1))
    b = layout_score_pages(score, page_w=1240, page_h=1754, style={"intra_system_blank_count": 0}, rng=random.Random(1))
    assert [(s.system_index, [st.y_center for st in s.staves]) for s in a] == [
        (s.system_index, [st.y_center for st in s.staves]) for s in b
    ]
    assert all(s.intra_system_blank_of is None for s in a)


def test_keep_tacet_staves_preserve_slots():
    import random

    score = _score(3, 8)
    # part 1 tacet (hidden) in bars 4..7 -> second system keeps its slot as a blank staff
    for m in score.parts[1].measures[4:]:
        m.events = []
        m.staff_hidden = False
    from hw_score_sim.musescore_compat import RestEvent

    for m in score.parts[1].measures[4:]:
        m.events = [RestEvent(duration_kind="whole", is_measure_rest=True, voice=1)]
    style = {"hide_empty_staves": True, "prerule_keep_tacet_staves": True}
    systems = layout_score_pages(score, page_w=1240, page_h=1754, style=style, rng=random.Random(2), hide_empty_staves=True)
    blanks = [s for s in systems if s.intra_system_blank_of is not None]
    hosts = {s.intra_system_blank_of for s in blanks}
    for h in hosts:
        host = next(s for s in systems if s.system_index == h)
        assert 1 not in host.part_indices  # tacet part is not an active staff
        assert host.part_indices == [0, 2]


# ---------------------------------------------------------------------------
# End-to-end renders (small CPU pages)
# ---------------------------------------------------------------------------


def test_render_debussy_topology_provenance_and_blank_gt(tmp_path):
    gt, _ = _render(tmp_path, "deb", _score(3, 8), intra_system_blank_count=2, inter_system_blank_prob=1.0)
    r = gt["group1d_realised"]
    assert r["n_intra_system_blank_staves"] >= 1
    intra = [s for s in gt["systems"] if s["intra_system_blank_of"] is not None]
    assert intra and all(s["is_blank_prerule"] for s in intra)
    json.loads((tmp_path / "deb.json").read_text(encoding="utf-8"))


def test_render_quartet_zero_gap_faint_braces(tmp_path):
    seed = next(
        s for s in range(500)
        if mt.sample_group1d_topology(s, "quartet_zero_gap")[0]["target_staves_per_page"] >= 12
    )
    gt, _ = _render(
        tmp_path,
        "quartet",
        _score(4, 8),
        seed=seed,
        group1d_topology="quartet_zero_gap",
        faint_prerule_brace_blend=0.15,
    )
    r = gt["group1d_realised"]
    assert r["zero_inter_system_gap"] is True
    assert abs(r["faint_prerule_brace_blend"] - 0.15) < 1e-9
    n_blank = gt["n_blank_prerule_staves"]
    assert n_blank >= 4  # continuous pre-ruled sheet continues beyond the music
    assert r["faint_prerule_blank_group_braces"] >= 1
    assert gt["group1d"]["topology"] == "quartet_zero_gap"


def test_render_deleted_bars_gt_omitted_and_mid_system(tmp_path):
    score = _score(2, 12)
    gt, out = _render(tmp_path, "del", score, deleted_bar_count=2)
    slots = gt["group1d_realised"]["deleted_bar_slots"]
    assert 1 <= len(slots) <= 2
    for s in slots:
        assert s["mid_system"] and s["gt_omitted"]
        assert 1 <= s["rel_in_system"] <= s["n_bars_in_system"] - 2
    assert gt["group1d_realised"]["gt_omits_deleted_bars"] is True
    # rendered measure count = GT count + decoys
    n_rendered_bars = sum(s["measure_end"] - s["measure_start"] for s in gt["systems"] if not s["is_blank_prerule"])
    n_gt_bars = n_rendered_bars - len(slots)
    assert n_gt_bars >= 1
    # original (GT) score object is untouched
    assert score.num_measures == 12


def test_deleted_bar_render_deterministic(tmp_path):
    score = _score(2, 12)
    gt_a, out_a = _render(tmp_path, "a", score, seed=11, deleted_bar_count=1)
    gt_b, out_b = _render(tmp_path, "b", score, seed=11, deleted_bar_count=1)
    assert gt_a["group1d_realised"]["deleted_bar_slots"] == gt_b["group1d_realised"]["deleted_bar_slots"]
    assert np.array_equal(np.asarray(Image.open(out_a)), np.asarray(Image.open(out_b)))


def test_deleted_bar_train_export_ranges_use_gt_indices(tmp_path):
    score = _score(2, 12)
    train = tmp_path / "train"
    gt, _ = _render(tmp_path, "exp", score, deleted_bar_count=1, export_train_dir=train)
    slots = gt["group1d_realised"]["deleted_bar_slots"]
    if not slots:
        pytest.skip("no mid-system slot for this synthetic score")
    n_gt = 0
    for ex in gt.get("train_exports", []):
        mx = Path(ex["musicxml"]) if ex.get("musicxml") else None
        if mx is not None and mx.exists():
            n_gt += mx.read_text(encoding="utf-8").count("<measure ") // 2
    # per-system MusicXML measure counts sum to GT bars only (decoys excluded)
    n_rendered_bars = sum(s["measure_end"] - s["measure_start"] for s in gt["systems"] if not s["is_blank_prerule"])
    assert n_gt == n_rendered_bars - len(slots)


# ---------------------------------------------------------------------------
# Ink occupancy mask
# ---------------------------------------------------------------------------


def test_canvas_occupancy_support_and_suspend():
    rng = np.random.default_rng(0)
    cv = StrokeCanvas(32, 32, (1.0, 1.0, 1.0), rng=rng)
    assert cv.ink_occupancy_mask is None
    cv.enable_ink_occupancy()
    a = np.zeros((4, 4), dtype=np.float32)
    a[1, 1] = 0.3
    cv.composite_patch(2, 2, 6, 6, a, np.array([0.1, 0.1, 0.1], dtype=np.float32))
    assert cv.ink_occupancy_mask.sum() == 1 and cv.ink_occupancy_mask[3, 3]
    with cv.occupancy_suspended():
        cv.composite_patch(10, 10, 14, 14, np.ones((4, 4), np.float32), np.array([0.1, 0.1, 0.1], dtype=np.float32))
    assert cv.ink_occupancy_mask.sum() == 1
    cv.composite_local_patch(
        20, 20, 22, 22, np.ones((2, 2), np.float32), np.full((2, 2, 3), 0.1, np.float32), np.array([0.1, 0.1, 0.1], np.float32)
    )
    assert cv.ink_occupancy_mask.sum() == 5


def test_render_ink_occupancy_mask_matches_ink(tmp_path):
    gt, out = _render(tmp_path, "occ", _score(2, 4), return_ink_occupancy_mask=True)
    info = gt["ink_occupancy_mask"]
    mask = np.asarray(Image.open(info["path"]))
    img = np.asarray(Image.open(out).convert("L")).astype(np.float32)
    assert mask.shape == img.shape and set(np.unique(mask)) <= {0, 255}
    on = mask == 255
    assert info["ink_pixels"] == int(on.sum()) > 0
    # ink is darker than paper on the mask, paper outside the mask is brighter than the ink inside
    assert img[on].mean() < img[~on].mean()
    # off by default: no extra artefact
    gt2, _ = _render(tmp_path, "occ_off", _score(2, 4))
    assert "ink_occupancy_mask" not in gt2
    assert not (tmp_path / "occ_off.ink_occupancy.png").exists()


def test_quartet_faint_brace_blend_is_continuous_distribution():
    spec = mt.DECLARED_DISTRIBUTIONS["quartet_zero_gap"]["faint_prerule_brace_blend"]
    assert spec[0] == "uniform" and 0.0 < spec[1] < spec[2] < 1.0
    vals = [mt.sample_group1d_topology(s, "quartet_zero_gap")[0]["faint_prerule_brace_blend"] for s in range(64)]
    assert len(set(vals)) >= 40
    assert min(vals) >= spec[1] - 1e-4 and max(vals) <= spec[2] + 1e-4


def test_deleted_bar_keeps_truthful_ink_occupancy_and_emits_top_level_slots(tmp_path):
    gt, out = _render(
        tmp_path,
        "del_occ",
        _score(2, 12),
        seed=42,
        group1d_topology="mozart_deleted_bar",
        return_ink_occupancy_mask=True,
    )
    slots = gt.get("deleted_bar_slots")
    assert slots and slots == gt["group1d_realised"]["deleted_bar_slots"]
    mask = np.asarray(Image.open(gt["ink_occupancy_mask"]["path"]))
    img = np.asarray(Image.open(out).convert("L")).astype(np.float32)
    for slot in slots:
        assert slot["gt_omitted"] is True
        x0, y0, x1, y1 = [int(round(v)) for v in slot["bbox_xyxy"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(mask.shape[1], x1), min(mask.shape[0], y1)
        roi_mask = mask[y0:y1, x0:x1] == 255
        roi_img = img[y0:y1, x0:x1]
        assert int(roi_mask.sum()) > 0
        # Truthful ink mask: crossed-out ink inside deleted_bar_slots is marked 1 (darker than paper).
        assert roi_img[roi_mask].mean() < roi_img[~roi_mask].mean()
