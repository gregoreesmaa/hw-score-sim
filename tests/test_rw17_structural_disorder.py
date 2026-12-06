"""Tests for RW-17 structural disorder upgrades:
1. colla_parte_prob wiring (0.04-0.08 on 18c-19c archival profiles) & rendering activation
2. inline_bar_crossout_prob on messy/draft profiles (OMR GT-safe, deterministic)
3. Relaxed inter-staff vertical collision margin on messy draft profiles
4. Subtle right-margin hand-extended staff overhang on messy draft profiles
"""

from __future__ import annotations

import pathlib
import random

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import (
    get_style,
    musescore_compat,
    profile_resolver,
    renderer,
)


def _make_empty_and_active_xml(n_measures: int = 12) -> str:
    """Create a 2-part score where part 2 has empty measures so colla_parte can trigger."""
    p1_bars = []
    p2_bars = []
    steps = ["C", "D", "E", "F", "G", "A", "B"]
    for m in range(1, n_measures + 1):
        attrs = ""
        if m == 1:
            attrs = (
                "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef></attributes>"
            )
        notes = "".join(
            f"<note><pitch><step>{steps[(m + k) % 7]}</step><octave>4</octave></pitch>"
            f"<duration>4</duration><type>quarter</type></note>"
            for k in range(4)
        )
        p1_bars.append(f'    <measure number="{m}">{attrs}{notes}</measure>')
        if m == 1:
            p2_bars.append(f'    <measure number="{m}">{attrs}{notes}</measure>')
        else:
            # Empty measure (no events) triggers colla_parte shorthand when enabled
            p2_bars.append(f'    <measure number="{m}"/>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list>'
        '<score-part id="P1"><part-name>Violin I</part-name></score-part>'
        '<score-part id="P2"><part-name>Violin II</part-name></score-part>'
        '</part-list>\n'
        '  <part id="P1">\n' + "\n".join(p1_bars) + "\n  </part>\n"
        '  <part id="P2">\n' + "\n".join(p2_bars) + "\n  </part>\n"
        "</score-partwise>\n"
    )


def _make_score_obj(n_measures: int = 36, n_parts: int = 2) -> musescore_compat.ParsedScore:
    parts = []
    for p_idx in range(n_parts):
        measures = []
        for m_idx in range(n_measures):
            evs = [
                musescore_compat.NoteEvent(
                    [(m_idx + k) % 9 - 2],
                    [None],
                    "quarter",
                )
                for k in range(4)
            ]
            measures.append(
                musescore_compat.MeasureData(
                    number=m_idx + 1,
                    clef="G",
                    key_fifths=0,
                    time_sig=(4, 4),
                    events=evs,
                )
            )
        parts.append(musescore_compat.PartData(name=f"P{p_idx + 1}", staff_index=p_idx, measures=measures))
    return musescore_compat.ParsedScore(source_path="rw17.musicxml", title="RW17 Test", parts=parts)


def test_colla_parte_prob_wired_on_18c_19c_archival_profiles(tmp_path: pathlib.Path) -> None:
    """18c-19c archival profiles get colla_parte_prob in [0.04, 0.08]; modern styles stay 0.0."""
    for style_name in ("baroque_quill_neat", "mozart_flowing_cursive", "beethoven_hurried_autograph"):
        st = get_style(style_name)
        res = profile_resolver.resolve_page_and_expressive_profile(st)
        assert 0.04 <= res["colla_parte_prob"] <= 0.08, f"{style_name}: {res['colla_parte_prob']}"

        res_hist = profile_resolver.apply_historical_era_profile(res)
        assert 0.04 <= res_hist["colla_parte_prob"] <= 0.08

        res_da = profile_resolver.apply_dense_archival_profile(st, layout_profile="oblong_12")
        assert 0.04 <= res_da["colla_parte_prob"] <= 0.08

        res_dl = profile_resolver.apply_dense_landscape_profile(st)
        assert 0.04 <= res_dl["colla_parte_prob"] <= 0.08

    # Modern style should default to 0.0
    modern = get_style("modern_jazz_lead_sheet")
    res_mod = profile_resolver.resolve_page_and_expressive_profile(modern)
    assert res_mod["colla_parte_prob"] == 0.0

    # Explicit override is preserved
    custom = get_style("mozart_flowing_cursive")
    custom["colla_parte_prob"] = 0.0
    res_override = profile_resolver.resolve_page_and_expressive_profile(custom)
    assert res_override["colla_parte_prob"] == 0.0

    # End-to-end activation: rendering empty measures with colla_parte_prob > 0 draws colla_parte marks
    xml_p = tmp_path / "colla.musicxml"
    xml_p.write_text(_make_empty_and_active_xml(n_measures=12), encoding="utf-8")
    st_cp = get_style("mozart_flowing_cursive")
    st_cp["colla_parte_prob"] = 1.0
    gt = renderer.render_score_handwritten(
        xml_p,
        st_cp,
        tmp_path / "colla.png",
        seed=42,
        page_w=1400,
        page_h=1800,
    )
    assert gt["layer3_counts"]["colla_parte"] > 0


def test_inline_bar_crossout_messy_draft_profiles_and_gt_safety(tmp_path: pathlib.Path) -> None:
    """Messy/draft profiles enable inline_bar_crossout_prob (~0.035-0.06); rendering is GT-safe & deterministic."""
    for messy_name in ("beethoven_hurried_autograph", "debussy_pencil_sketch"):
        st = get_style(messy_name)
        res = profile_resolver.resolve_page_and_expressive_profile(st)
        assert 0.035 <= res["inline_bar_crossout_prob"] <= 0.06, f"{messy_name}: {res['inline_bar_crossout_prob']}"

    # Fair copy / historical_clean stays 0.0
    neat = get_style("baroque_quill_neat")
    res_clean = profile_resolver.resolve_page_and_expressive_profile(neat, historical_clean=True)
    assert res_clean["inline_bar_crossout_prob"] == 0.0

    # Dense archival rushed_sketch_10 enables inline_bar_crossout_prob
    res_rushed = profile_resolver.apply_dense_archival_profile(
        get_style("beethoven_hurried_autograph"), layout_profile="rushed_sketch_10"
    )
    assert 0.04 <= res_rushed["inline_bar_crossout_prob"] <= 0.06

    # End-to-end rendering with inline_bar_crossout_prob=1.0 draws GT-safe inline_bar_crossout & is deterministic
    xml_p = tmp_path / "inline_xout.musicxml"
    xml_p.write_text(_make_empty_and_active_xml(n_measures=10), encoding="utf-8")

    st_a = get_style("beethoven_hurried_autograph")
    st_a["inline_bar_crossout_prob"] = 1.0
    st_a["in_bar_crossout_prob"] = 0.0
    st_a["scratch_out_prob"] = 0.0
    out_a = tmp_path / "xout_a.png"
    out_b = tmp_path / "xout_b.png"
    gt_a = renderer.render_score_handwritten(xml_p, st_a, out_a, seed=101, page_w=1400, page_h=1800)
    gt_b = renderer.render_score_handwritten(xml_p, st_a, out_b, seed=101, page_w=1400, page_h=1800)

    marks_a = [m for m in gt_a.get("manuscript_marks", []) if m.get("kind") == "inline_bar_crossout"]
    assert len(marks_a) >= 1, f"Expected inline_bar_crossout mark, got: {gt_a.get('manuscript_marks', [])}"
    assert all(m.get("gt_safe") is True for m in marks_a)
    assert gt_a["manuscript_summary"]["omr_gt_corrupted"] is False
    # Bit-identical determinism
    assert np.array_equal(np.asarray(Image.open(out_a)), np.asarray(Image.open(out_b)))

    # GT system/measure layout is identical whether inline_bar_crossout_prob is 0.0 or 1.0
    st_off = dict(st_a)
    st_off["inline_bar_crossout_prob"] = 0.0
    gt_off = renderer.render_score_handwritten(xml_p, st_off, tmp_path / "xout_off.png", seed=101, page_w=1400, page_h=1800)
    assert [(s["measure_start"], s["measure_end"]) for s in gt_a["systems"]] == [
        (s["measure_start"], s["measure_end"]) for s in gt_off["systems"]
    ]


def test_inter_staff_collision_relaxation_and_right_margin_overhang(tmp_path: pathlib.Path) -> None:
    """Messy draft profiles relax inter-staff collision margins and add right-margin staff overhang."""
    for messy_name in ("beethoven_hurried_autograph", "debussy_pencil_sketch"):
        res = profile_resolver.resolve_page_and_expressive_profile(get_style(messy_name))
        assert 0.35 <= res["inter_staff_collision_relax_sp"] <= 0.65
        assert 0.35 <= res["right_margin_staff_overhang_prob"] <= 0.70
        assert 1.2 <= res["right_margin_staff_overhang_sp"] <= 3.2

    # Tighter vertical packing with inter_staff_collision_relax_sp > 0
    score = _make_score_obj(n_measures=40, n_parts=2)
    st_base = {
        "vertical_rhythm_mode": "crushed_collision_sketch",
        "sp": 14.0,
        "inter_staff_collision_relax_sp": 0.0,
    }
    st_relax = {
        "vertical_rhythm_mode": "crushed_collision_sketch",
        "sp": 14.0,
        "inter_staff_collision_relax_sp": 0.65,
    }
    sys_base = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_base, rng=random.Random(21))
    sys_relax = renderer.layout_score_pages(score, page_w=1650, page_h=2200, style=st_relax, rng=random.Random(21))
    assert len(sys_relax) >= len(sys_base)
    intra_base = sys_base[0].staves[1].y_center - sys_base[0].staves[0].y_center
    intra_relax = sys_relax[0].staves[1].y_center - sys_relax[0].staves[0].y_center
    assert intra_relax < intra_base, f"Expected relaxed intra-staff gap < base: {intra_relax} vs {intra_base}"
    # Floor remains legible (>= 5.6 * sp)
    assert intra_relax >= 5.6 * sys_relax[0].staves[0].sp - 1e-4

    # Right-margin hand-extended staff overhang draws pixels past x_right without altering x_right
    xml_p = tmp_path / "overhang.musicxml"
    xml_p.write_text(_make_empty_and_active_xml(n_measures=10), encoding="utf-8")

    st_ovh = get_style("debussy_pencil_sketch")
    st_ovh["right_margin_staff_overhang_prob"] = 1.0
    st_ovh["right_margin_staff_overhang_sp"] = 2.8
    st_ovh["inline_bar_crossout_prob"] = 0.0
    st_ovh["in_bar_crossout_prob"] = 0.0
    st_ovh["scratch_out_prob"] = 0.0

    st_no_ovh = dict(st_ovh)
    st_no_ovh["right_margin_staff_overhang_prob"] = 0.0
    st_no_ovh["right_margin_staff_overhang_sp"] = 0.0

    p_ovh = tmp_path / "ovh.png"
    p_no = tmp_path / "no_ovh.png"
    gt_ovh = renderer.render_score_handwritten(xml_p, st_ovh, p_ovh, seed=55, page_w=1400, page_h=1800, clean_paper=True)
    gt_no = renderer.render_score_handwritten(xml_p, st_no_ovh, p_no, seed=55, page_w=1400, page_h=1800, clean_paper=True)

    assert gt_ovh["layer3_counts"]["right_staff_overhang"] > 0
    assert gt_no["layer3_counts"]["right_staff_overhang"] == 0
    active_staves_ovh = [st for s in gt_ovh["systems"] if not s["is_blank_prerule"] for st in s["staves"]]
    active_staves_no = [st for s in gt_no["systems"] if not s["is_blank_prerule"] for st in s["staves"]]
    assert any(st["right_overhang_px"] > 2.0 for st in active_staves_ovh)
    # GT x_right stays identical
    assert [st["x_right"] for st in active_staves_ovh] == [st["x_right"] for st in active_staves_no]

    # Pixels past x_right on the first active staff actually contain drawn ink
    arr_ovh = np.asarray(Image.open(p_ovh), dtype=np.float32)
    arr_no = np.asarray(Image.open(p_no), dtype=np.float32)
    st0 = active_staves_ovh[0]
    x0_chk = int(round(st0["x_right"])) + 4
    x1_chk = min(arr_ovh.shape[1] - 1, int(round(st0["x_right"] + st0["right_overhang_px"])))
    y0_chk = max(0, int(round(st0["y_center"] - 2.5 * st0["sp"])))
    y1_chk = min(arr_ovh.shape[0], int(round(st0["y_center"] + 2.5 * st0["sp"])))
    diff_strip = np.abs(arr_ovh[y0_chk:y1_chk, x0_chk:x1_chk] - arr_no[y0_chk:y1_chk, x0_chk:x1_chk])
    assert float(diff_strip.max()) > 10.0, "Expected visible staff-overhang ink past x_right"
