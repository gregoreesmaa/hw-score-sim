"""Unit tests for hw-score-sim v0.9.1 archival sim-to-real upgrades:
1. Sub-6px sp_1024 dense archival & dense_quartet layout regimes
2. Faint sepia & pencil hairline ink contrast profiles alongside bold iron-gall
3. Subtle/asymmetric scanner edge borders & bottom empty pre-ruled staves (zero GT tokens)
4. ScribeSampler archival_preset / mixed contrast / determinism
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import (
    ALL_ARCHIVAL_LAYOUT_PROFILES,
    DENSE_ARCHIVAL_LAYOUT_PROFILES,
    HAIRLINE_INK_MODES,
    SCANNER_BORDER_MODES,
    ScribeSampler,
    apply_archival_border_and_staves_profile,
    apply_dense_archival_profile,
    apply_hairline_ink_profile,
    render_score_handwritten,
)


def _make_quartet_xml(n_measures: int = 24) -> str:
    parts_meta = [
        ("P1", "Violin I", "G", 2, 5),
        ("P2", "Violin II", "G", 2, 4),
        ("P3", "Viola", "C", 3, 4),
        ("P4", "Cello", "F", 4, 3),
    ]
    part_list = "\n    ".join(
        f'<score-part id="{pid}"><part-name>{pname}</part-name></score-part>'
        for pid, pname, _, _, _ in parts_meta
    )
    steps = ["C", "D", "E", "F", "G", "A", "B"]
    parts_xml = []
    for p_idx, (pid, _, clef_s, clef_l, octv) in enumerate(parts_meta):
        measures = []
        for m in range(1, n_measures + 1):
            attrs = ""
            if m == 1:
                attrs = (
                    f"<attributes><divisions>4</divisions><key><fifths>1</fifths></key>"
                    f"<time><beats>4</beats><beat-type>4</beat-type></time>"
                    f"<clef><sign>{clef_s}</sign><line>{clef_l}</line></clef></attributes>"
                )
            notes = "".join(
                f"<note><pitch><step>{steps[(m + i + p_idx) % 7]}</step><octave>{octv}</octave></pitch>"
                f"<duration>4</duration><type>quarter</type></note>"
                for i in range(4)
            )
            measures.append(f'<measure number="{m}">{attrs}{notes}</measure>')
        parts_xml.append(f'<part id="{pid}">{"".join(measures)}</part>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        f"<part-list>{part_list}</part-list>"
        f'{"".join(parts_xml)}'
        "</score-partwise>"
    )


def _interior_p50_p5(png_path: Path, low_pct: float = 5.0) -> float:
    arr = np.asarray(Image.open(png_path).convert("L"), dtype=np.float32)
    h, w = arr.shape
    crop = arr[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    return float(np.percentile(crop, 50) - np.percentile(crop, low_pct))


def test_dense_v091_profiles_hit_sub_6px_sp_1024(tmp_path: Path) -> None:
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_make_quartet_xml(24), encoding="utf-8")

    for name in ("dense_quartet", "dense_archival_16", "dense_archival_18"):
        assert name in DENSE_ARCHIVAL_LAYOUT_PROFILES
        assert name in ALL_ARCHIVAL_LAYOUT_PROFILES
        st = apply_dense_archival_profile({"name": "q", "era": "classical"}, layout_profile=name)
        assert st["dense_archival_fill_page"] is True
        assert st["dense_archival_sp_divisor"] >= 10.5

    # Render oblong 4-staff dense_quartet and portrait dense_archival_18
    gt_q = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        tmp_path / "dense_q.png",
        seed=11,
        page_w=1500,
        page_h=1080,
        dense_archival=True,
        archival_layout="dense_quartet",
    )
    sps_q = [st["sp"] for s in gt_q["systems"] if not s["is_blank_prerule"] for st in s["staves"]]
    sp1024_q = (sum(sps_q) / len(sps_q)) * 1024.0 / 1500.0
    assert 4.2 <= sp1024_q <= 5.8, f"dense_quartet sp_1024={sp1024_q:.2f} out of [4.2, 5.8]"

    gt_p = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        tmp_path / "dense_p.png",
        seed=12,
        page_w=1120,
        page_h=1500,
        dense_archival=True,
        archival_layout="dense_archival_18",
    )
    sps_p = [st["sp"] for s in gt_p["systems"] if not s["is_blank_prerule"] for st in s["staves"]]
    sp1024_p = (sum(sps_p) / len(sps_p)) * 1024.0 / 1500.0
    assert 4.1 <= sp1024_p <= 5.8, f"dense_archival_18 sp_1024={sp1024_p:.2f} out of [4.1, 5.8]"


def test_hairline_ink_profiles_produce_faint_contrast_range(tmp_path: Path) -> None:
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_make_quartet_xml(20), encoding="utf-8")

    for mode in HAIRLINE_INK_MODES:
        base = {"name": f"hl_{mode}", "era": "romantic"}
        snap = dict(base)
        st = apply_hairline_ink_profile(base, mode=mode)
        assert base == snap
        assert st["hairline_ink_mode"] == mode
        assert "scan_ink_profile" not in st
        assert st["staff_line_weight_profile"] == "uniform"

        out_png = tmp_path / f"hl_{mode}.png"
        gt = render_score_handwritten(
            xml_path,
            "baroque_quill_neat",
            out_png,
            seed=21,
            page_w=1400,
            page_h=1050,
            dense_archival=True,
            archival_layout="dense_quartet",
            ink_contrast_mode=mode,
        )
        assert gt["hairline_ink_mode"] == mode
        c = _interior_p50_p5(out_png)
        assert 25.0 <= c <= 115.0, f"{mode} interior p50-p5={c:.1f} out of faint range"

    bold_png = tmp_path / "bold.png"
    render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        bold_png,
        seed=21,
        page_w=1400,
        page_h=1050,
        dense_archival=True,
        archival_layout="dense_quartet",
        ink_contrast_mode="bold",
    )
    assert _interior_p50_p5(bold_png, low_pct=1.0) > _interior_p50_p5(tmp_path / "hl_faint_sepia.png", low_pct=1.0)
    assert _interior_p50_p5(bold_png) >= _interior_p50_p5(tmp_path / "hl_faint_sepia.png")


def test_scanner_borders_and_bottom_blank_staves_visual_only(tmp_path: Path) -> None:
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_make_quartet_xml(28), encoding="utf-8")

    for bmode in SCANNER_BORDER_MODES:
        st = apply_archival_border_and_staves_profile({"name": "b"}, scanner_border_mode=bmode, bottom_blank_staves=2)
        assert st["scanner_border_mode"] == bmode
        assert st["bottom_blank_staves_count"] == 2

    out_png = tmp_path / "border_blank.png"
    gt = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        out_png,
        seed=33,
        page_w=1500,
        page_h=1120,
        dense_archival=True,
        archival_layout="dense_quartet",
        scanner_border_mode="asymmetric_dark",
        bottom_blank_staves=2,
        export_train_dir=tmp_path / "strips",
    )
    assert gt["scanner_border_mode"] == "asymmetric_dark"
    blank_sys = [s for s in gt["systems"] if s["is_blank_prerule"]]
    active_sys = [s for s in gt["systems"] if not s["is_blank_prerule"]]
    assert len(blank_sys) >= 1
    assert len(active_sys) >= 1
    # Purely visual: zero GT train exports emitted for blank pre-ruled staves
    exported_indices = {e["system_index"] for e in gt.get("train_exports", [])}
    for bs in blank_sys:
        assert bs["system_index"] not in exported_indices
        assert bs["measure_start"] == 0 and bs["measure_end"] == 0


def test_sampler_archival_v091_distribution_and_determinism() -> None:
    s1 = ScribeSampler("wild_archive", master_seed=91, archival_preset="archival_v091")
    a, seed_a = s1.sample("piece_0", 0)
    b, seed_b = s1.sample("piece_0", 0)
    assert a == b and seed_a == seed_b

    dense_n = 0
    hairline_n = 0
    border_n = 0
    blank_n = 0
    N = 80
    for i in range(N):
        st, _ = s1.sample(f"piece_{i}", 0)
        if st.get("archival_layout_profile") in DENSE_ARCHIVAL_LAYOUT_PROFILES:
            dense_n += 1
        if st.get("hairline_ink_mode") in HAIRLINE_INK_MODES:
            hairline_n += 1
        if st.get("scanner_border_mode", "none") != "none":
            border_n += 1
        if (st.get("bottom_blank_staves_count") or 0) > 0:
            blank_n += 1

    assert 15 <= dense_n <= 50, f"dense_n={dense_n}/{N}"
    assert 15 <= hairline_n <= 48, f"hairline_n={hairline_n}/{N}"
    assert 10 <= border_n <= 40, f"border_n={border_n}/{N}"
    assert 10 <= blank_n <= 40, f"blank_n={blank_n}/{N}"

    sq = ScribeSampler("wild_archive", master_seed=91, archival_preset="dense_quartet")
    st_sq, _ = sq.sample("sq_0", 0)
    assert st_sq["archival_layout_profile"] == "dense_quartet"
