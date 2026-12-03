"""Unit tests for hw-score-sim v0.9.2 faint_sepia_bleed archival preset:
1. Hairline iron-gall sepia ink (0.6-1.1 px strokes, warm brown-sepia RGB, p50-p5 in [30, 90])
2. Horizontally mirrored, slightly blurred low-opacity (0.06-0.16) verso bleed-through on warm parchment
3. Continuous foreground staff lines and readable noteheads
4. ScribeSampler ~25% share in v091_archival / archival_v091 / archival_diversity=True and CLI flags
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import (
    ALL_ARCHIVAL_LAYOUT_PROFILES,
    HAIRLINE_INK_MODES,
    ScribeSampler,
    apply_dense_archival_profile,
    apply_hairline_ink_profile,
    cli,
    render_score_handwritten,
)


def _make_score_xml(n_parts: int = 4, n_measures: int = 20) -> str:
    parts_meta = [
        ("P1", "Violin I", "G", 2, 5),
        ("P2", "Violin II", "G", 2, 4),
        ("P3", "Viola", "C", 3, 4),
        ("P4", "Cello", "F", 4, 3),
    ][:n_parts]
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


def _interior_p50_p5(png_path: Path) -> float:
    arr = np.asarray(Image.open(png_path).convert("L"), dtype=np.float32)
    h, w = arr.shape
    crop = arr[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    return float(np.percentile(crop, 50) - np.percentile(crop, 5))


def test_faint_sepia_bleed_profile_keys_and_non_mutation() -> None:
    assert "faint_sepia_bleed" in HAIRLINE_INK_MODES
    assert "faint_sepia_bleed" in ALL_ARCHIVAL_LAYOUT_PROFILES

    base = {"name": "hensel_test", "era": "romantic"}
    snap = dict(base)
    st = apply_hairline_ink_profile(base, mode="faint_sepia_bleed")
    assert base == snap
    assert st["hairline_ink_mode"] == "faint_sepia_bleed"
    assert "scan_ink_profile" not in st
    assert st["staff_line_weight_profile"] == "uniform"
    assert st["staff_dry_skip_prob"] == 0.0
    assert 0.6 <= float(st["staff_line_min_px"]) <= 1.1
    assert 0.6 <= float(st["staff_line_max_px"]) <= 1.1
    assert 0.06 <= float(st["verso_bleed_alpha"]) <= 0.16
    assert st["verso_bleed_invert"] is True
    assert float(st["verso_bleed_blur_px"]) >= 1.2

    ir, ig, ib = st["ink_rgb"]
    assert ir > ig > ib, f"Expected warm sepia ink_rgb (R>G>B), got {st['ink_rgb']}"
    pr, pg, pb = st["paper_rgb"]
    assert pr > pg > pb, f"Expected warm parchment paper_rgb (R>G>B), got {st['paper_rgb']}"

    st_clean = apply_hairline_ink_profile(base, mode="faint_sepia_bleed", clean_paper=True)
    assert st_clean["verso_bleed_alpha"] is None
    assert st_clean["bleed_through"] == 0.0

    st_lay = apply_dense_archival_profile(base, layout_profile="faint_sepia_bleed")
    assert st_lay["archival_layout_profile"] == "faint_sepia_bleed"
    assert st_lay["hairline_ink_mode"] == "faint_sepia_bleed"
    assert 0.06 <= float(st_lay["verso_bleed_alpha"]) <= 0.16


def test_faint_sepia_bleed_render_contrast_and_staff_continuity(tmp_path: Path) -> None:
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_make_score_xml(n_parts=4, n_measures=20), encoding="utf-8")

    # 1) Via --ink-contrast-mode faint_sepia_bleed on dense_quartet
    out_ic = tmp_path / "ic_fsb.png"
    gt_ic = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        out_ic,
        seed=92,
        page_w=1400,
        page_h=1050,
        dense_archival=True,
        archival_layout="dense_quartet",
        ink_contrast_mode="faint_sepia_bleed",
    )
    assert gt_ic["hairline_ink_mode"] == "faint_sepia_bleed"
    assert 0.06 <= float(gt_ic["verso_bleed_alpha"]) <= 0.16
    c_ic = _interior_p50_p5(out_ic)
    assert 30.0 <= c_ic <= 90.0, f"faint_sepia_bleed (ink_contrast_mode) p50-p5={c_ic:.1f} outside [30, 90]"

    # 2) Via --archival-layout faint_sepia_bleed on portrait score
    out_lay = tmp_path / "lay_fsb.png"
    gt_lay = render_score_handwritten(
        xml_path,
        "mozart_flowing_cursive",
        out_lay,
        seed=93,
        page_w=1400,
        page_h=1800,
        archival_layout="faint_sepia_bleed",
    )
    assert gt_lay["hairline_ink_mode"] == "faint_sepia_bleed"
    assert gt_lay["archival_layout_profile"] == "faint_sepia_bleed"
    c_lay = _interior_p50_p5(out_lay)
    assert 30.0 <= c_lay <= 90.0, f"faint_sepia_bleed (archival_layout) p50-p5={c_lay:.1f} outside [30, 90]"

    # Warm parchment RGB check
    rgb = np.asarray(Image.open(out_lay).convert("RGB"), dtype=np.float32)
    assert rgb[:, :, 0].mean() > rgb[:, :, 1].mean() > rgb[:, :, 2].mean()

    # Continuous foreground staff lines check: along system 0 staff 0 center line,
    # almost every column in [x_left+20, x_right-20] must show darker-than-paper pixels within +/-3px.
    gray = np.asarray(Image.open(out_lay).convert("L"), dtype=np.float32)
    paper_med = float(np.median(gray))
    st0 = gt_lay["systems"][0]["staves"][0]
    x0 = int(st0["x_left"]) + 20
    x1 = int(st0["x_right"]) - 20
    yc = int(round(st0["y_center"]))
    band = gray[max(0, yc - 4) : min(gray.shape[0], yc + 5), x0:x1]
    col_min = band.min(axis=0)
    continuous_frac = float(np.mean(col_min < paper_med - 10.0))
    assert continuous_frac >= 0.90, f"Staff line continuity too low: {continuous_frac:.3f}"


def test_faint_sepia_bleed_verso_bleed_variance_in_blank_margins(tmp_path: Path) -> None:
    xml_path = tmp_path / "short.musicxml"
    xml_path.write_text(_make_score_xml(n_parts=1, n_measures=6), encoding="utf-8")

    # Disable blank pre-ruled staves so the bottom half is pure blank paper + verso bleed
    from hw_score_sim import get_style, register_style

    st_cfg = get_style("baroque_quill_neat")
    st_cfg["dense_fill_blank_staves"] = False
    st_cfg["blank_prerule_prob"] = 0.0
    register_style("_test_fsb_blank_margin", st_cfg, overwrite=True)

    p_bleed = tmp_path / "with_bleed.png"
    p_nobleed = tmp_path / "no_bleed.png"
    render_score_handwritten(
        xml_path,
        "_test_fsb_blank_margin",
        p_bleed,
        seed=77,
        page_w=1200,
        page_h=1600,
        archival_layout="faint_sepia_bleed",
    )
    render_score_handwritten(
        xml_path,
        "_test_fsb_blank_margin",
        p_nobleed,
        seed=77,
        page_w=1200,
        page_h=1600,
        archival_layout="faint_sepia_bleed",
        verso_bleed=0.0,
    )

    a_b = np.asarray(Image.open(p_bleed).convert("L"), dtype=np.float32)
    a_n = np.asarray(Image.open(p_nobleed).convert("L"), dtype=np.float32)
    # Blank bottom margin region (60%-88% height, 12%-88% width)
    reg_b = a_b[int(1600 * 0.60) : int(1600 * 0.88), int(1200 * 0.12) : int(1200 * 0.88)]
    reg_n = a_n[int(1600 * 0.60) : int(1600 * 0.88), int(1200 * 0.12) : int(1200 * 0.88)]
    diff = np.abs(reg_b - reg_n)
    assert float(diff.std()) > 0.25, f"Expected non-zero verso bleed variance in blank margin, got std={diff.std():.4f}"
    assert float(diff.max()) >= 3.0, f"Expected visible verso bleed delta in blank margin, got max={diff.max():.2f}"
    # Remove slow vertical vignette trend so verso-bleed variance is not masked by 1px post-PSF CCD noise
    reg_b_dt = reg_b - reg_b.mean(axis=1, keepdims=True)
    reg_n_dt = reg_n - reg_n.mean(axis=1, keepdims=True)
    assert float(reg_b_dt.var()) > float(reg_n_dt.var()) or float(diff.var()) > 0.10, (
        "Verso bleed should add measurable texture variance in blank parchment margins"
    )


def test_sampler_v092_faint_sepia_bleed_share_and_aliases() -> None:
    N = 200
    for kw in (
        {"archival_preset": "archival_v091"},
        {"archival_preset": "v091_archival"},
        {"archival_diversity": True},
    ):
        smp = ScribeSampler("wild_archive", master_seed=92, **kw)
        n_fsb = 0
        for i in range(N):
            st, _ = smp.sample(f"piece_{i}", 0)
            if st.get("hairline_ink_mode") == "faint_sepia_bleed":
                n_fsb += 1
                assert 0.04 <= float(st["verso_bleed_alpha"]) <= 0.19
        assert 30 <= n_fsb <= 75, f"{kw}: faint_sepia_bleed share={n_fsb}/{N} outside ~25% band [30, 75]"

    # Direct preset and ink_contrast_mode determinism
    s_direct = ScribeSampler("wild_archive", master_seed=92, archival_preset="faint_sepia_bleed")
    st1, seed1 = s_direct.sample("hensel_0", 0)
    st2, seed2 = s_direct.sample("hensel_0", 0)
    assert st1 == st2 and seed1 == seed2
    assert st1["hairline_ink_mode"] == "faint_sepia_bleed"
    assert st1["archival_layout_profile"] == "faint_sepia_bleed"
    assert 0.04 <= float(st1["verso_bleed_alpha"]) <= 0.19


def test_cli_faint_sepia_bleed_flags(tmp_path: Path) -> None:
    xml_path = tmp_path / "cli_test.musicxml"
    xml_path.write_text(_make_score_xml(n_parts=2, n_measures=8), encoding="utf-8")
    out_dir = tmp_path / "out_cli"
    rc = cli.main(
        [
            "--input",
            str(xml_path),
            "--styles",
            "baroque_quill_neat",
            "--out-dir",
            str(out_dir),
            "--page-w",
            "900",
            "--page-h",
            "1100",
            "--archival-layout",
            "faint_sepia_bleed",
            "--ink-contrast-mode",
            "faint_sepia_bleed",
        ]
    )
    assert rc == 0
    png = out_dir / "cli_test__baroque_quill_neat.png"
    assert png.exists() and png.stat().st_size > 1000
