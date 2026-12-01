"""Unit tests for v0.9.7 archival sp scale alignment, oblique calligraphic nib anisotropy, and scan-only bench mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hw_score_sim import profile_resolver, realism_bench, renderer, stroke_engine


def test_dense_archival_sp_scale_matches_real_rism_band(tmp_path: Path) -> None:
    """Dense archival layout profiles render sp_1024 inside Real RISM's ~5.0-7.2 px band."""
    import random
    from hw_score_sim.musescore_compat import parse_score

    page_w, page_h = 1650, 2200
    scale_1024 = 1024.0 / float(max(page_w, page_h))
    measures_xml = "".join(
        f'<measure number="{i + 1}">'
        + ('<attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>' if i == 0 else "")
        + '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + "</measure>"
        for i in range(12)
    )
    xml_path = tmp_path / "mini.musicxml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1">{measures_xml}</part></score-partwise>',
        encoding="utf-8",
    )
    score = parse_score(xml_path)

    for prof in ("compact_12", "compact_oblong_12", "compact_14", "compact_16", "portrait_12", "oblong_12"):
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"test_{prof}", "era": "classical"},
            layout_profile=prof,
        )
        assert 28.0 <= float(st["nib_angle_deg"]) <= 52.0
        assert float(st["nib_anisotropy"]) >= 0.56
        assert float(st["ink_pooling"]) >= 0.30

        systems = renderer.layout_score_pages(
            score,
            page_w=page_w,
            page_h=page_h,
            style=st,
            rng=random.Random(42),
        )
        assert systems, f"No systems planned for {prof}"
        sp_raw = float(systems[0].staves[0].sp)
        sp_1024 = sp_raw * scale_1024
        assert 4.3 <= sp_1024 <= 7.25, f"{prof}: expected sp_1024 in [4.3, 7.25], got {sp_1024:.2f}"


def test_oblique_calligraphic_nib_anisotropy_and_pooling_contrast() -> None:
    """Strengthened broad-nib oblique anisotropy sharpens angled strokes and preserves pre-PSF quill pooling."""
    ink = (0.08, 0.06, 0.05)
    bg = (0.91, 0.86, 0.75)

    # 1. Compare circular vs oblique broad-nib flag/beam strokes
    pts_diag = np.column_stack([np.linspace(20.0, 110.0, 40), np.linspace(24.0, 104.0, 40)])
    c_round = stroke_engine.StrokeCanvas(128, 128, bg, rng=np.random.default_rng(7))
    stroke_engine.draw_calligraphic_polyline(
        c_round,
        pts_diag,
        ink,
        7.0,
        style={"nib_angle_deg": 40.0, "nib_anisotropy": 0.0, "nib_min_ratio": 0.90, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="flag",
    )
    c_oblique = stroke_engine.StrokeCanvas(128, 128, bg, rng=np.random.default_rng(7))
    stroke_engine.draw_calligraphic_polyline(
        c_oblique,
        pts_diag,
        ink,
        7.0,
        style={"nib_angle_deg": 40.0, "nib_anisotropy": 0.85, "nib_min_ratio": 0.45, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="flag",
    )
    diff = float(np.abs(c_oblique.buf - c_round.buf).mean())
    assert diff > 0.003, f"Expected measurable oblique broad-nib shape difference, got {diff:.5f}"

    # 2. Pre-PSF quill-ink pooling stays active even when ink_mass is high (no corner_damp over-suppression)
    pts_h = np.column_stack([np.linspace(16.0, 240.0, 64), np.full(64, 64.0)])
    c_no_pool = stroke_engine.StrokeCanvas(256, 128, bg, rng=np.random.default_rng(13))
    stroke_engine.draw_calligraphic_polyline(
        c_no_pool,
        pts_h,
        ink,
        32.0,
        style={"ink_pooling": 0.0, "ink_mass": 0.60, "grain_strength": 0.0, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="beam",
    )
    c_pool = stroke_engine.StrokeCanvas(256, 128, bg, rng=np.random.default_rng(13))
    stroke_engine.draw_calligraphic_polyline(
        c_pool,
        pts_h,
        ink,
        32.0,
        style={"ink_pooling": 0.55, "ink_mass": 0.60, "grain_strength": 0.0, "wobble_px": 0.0, "tremor_px": 0.0},
        kind="beam",
    )
    core_no = c_no_pool.buf[56:72, 32:224, 1]
    core_yes = c_pool.buf[56:72, 32:224, 1]
    assert float(core_yes.std()) > float(core_no.std()) + 0.025, (
        f"Expected strong pre-PSF quill pooling under high ink_mass: yes={core_yes.std():.4f} vs no={core_no.std():.4f}"
    )


def test_estimate_staff_spacing_resists_tilt_and_subharmonics() -> None:
    """Skew-tolerant 12-strip ACF recovers true 7 px staff spacing under mild 3 deg tilt without 2x/3x lock."""
    h, w = 512, 384
    img = Image.new("L", (w, h), 235)
    draw = ImageDraw.Draw(img)
    sp_true = 7
    for sys_y in range(60, h - 60, 75):
        for k in range(5):
            y = sys_y + k * sp_true
            draw.line([(20, y), (w - 20, y)], fill=40, width=1)
    tilted = img.rotate(3.0, resample=Image.Resampling.BILINEAR, fillcolor=235)
    sp_est, prom = realism_bench.estimate_staff_spacing_px(np.asarray(tilted, dtype=np.float64) / 255.0)
    assert sp_est is not None and abs(sp_est - sp_true) <= 1.0, f"Expected sp~{sp_true}, got {sp_est} (prom={prom:.3f})"


def test_realism_bench_scan_only_mode_and_sp_confounder_summary(tmp_path: Path) -> None:
    """--scan-only bypasses photo_degrade_bin and logs eval_mode + sp_scale_ratio in report summary."""
    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_sheet(path: Path, sp: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        arr = np.full((384, 300, 3), 232, dtype=np.uint8)
        arr = np.clip(arr.astype(np.int16) + rng.integers(-6, 7, size=arr.shape), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for sys_y in range(44, 340, 62):
            for k in range(5):
                y = sys_y + k * sp
                draw.line([(24, y), (276, y)], fill=(45, 38, 32), width=1)
            for x in range(42, 260, 26):
                draw.ellipse([x - 4, sys_y + sp - 3, x + 4, sys_y + sp + 3], fill=(30, 25, 22))
        im.save(path, format="PNG")

    for i in range(4):
        _make_sheet(real_dir / f"msreal{i}_p0.png", sp=7, seed=10 + i)
        _make_sheet(sim_dir / f"mssim{i}_p0.png", sp=7, seed=100 + i)

    # Supply a nonexistent photo_degrade_bin: scan_only=True MUST bypass it without error.
    report = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=4,
        patches_per_page=2,
        epochs=1,
        folds=2,
        device="cpu",
        photo_degrade_bin=tmp_path / "nonexistent_photo_degrade.exe",
        scan_only=True,
        patch_views=[],
        skip_fullpage=True,
        seed=42,
    )
    assert report["config"]["eval_mode"] == "scan_only"
    assert report["config"]["scan_only"] is True
    assert report["config"]["photo_degrade_bin"] is None
    summary = report["summary"]
    assert summary["eval_mode"] == "scan_only"
    assert summary["sp_scale_ratio"] is not None
    assert abs(float(summary["sp_scale_ratio"]) - 1.0) < 0.25
    assert summary["sp_scale_confounded"] is False
    assert "patch_sp_scale_ratio" in summary
    assert "patch_sp_scale_confounded" in summary
