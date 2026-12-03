"""Unit tests for v0.9.8 optical edge softness, large-scale oblong profiles, warm iron-gall chroma & Probe C5."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hw_score_sim import profile_resolver, realism_bench, renderer, stroke_engine
from hw_score_sim.musescore_compat import parse_score


def _write_mini_score(path: Path, n_measures: int = 12) -> Path:
    measures_xml = "".join(
        f'<measure number="{i + 1}">'
        + (
            '<attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            if i == 0
            else ""
        )
        + '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + '<note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>'
        + "</measure>"
        for i in range(n_measures)
    )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1">{measures_xml}</part></score-partwise>',
        encoding="utf-8",
    )
    return path


def test_large_archival_profiles_and_page_geometry_sampler(tmp_path: Path) -> None:
    """Large 6-8 staff archival profiles unlock sp_1024 ~ 9-14 px and realistic landscape/portrait diversity."""
    score = parse_score(_write_mini_score(tmp_path / "mini.musicxml"))
    for prof, (pw, ph) in (
        ("archival_oblong_6", (2200, 1680)),
        ("archival_oblong_8", (2200, 1700)),
        ("archival_portrait_8", (1620, 2200)),
    ):
        assert prof in profile_resolver.LARGE_ARCHIVAL_LAYOUT_PROFILES
        assert prof in profile_resolver.ALL_ARCHIVAL_LAYOUT_PROFILES
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"test_{prof}", "era": "classical"},
            layout_profile=prof,
        )
        assert 30.0 <= float(st["nib_angle_deg"]) <= 50.0
        assert -8.0 <= float(st["slant_deg"]) <= 12.0
        systems = renderer.layout_score_pages(score, page_w=pw, page_h=ph, style=st, rng=random.Random(42))
        assert systems
        sp_1024 = float(systems[0].staves[0].sp) * (1024.0 / float(max(pw, ph)))
        assert 8.5 <= sp_1024 <= 14.6, f"{prof}: expected sp_1024 in [8.5, 14.6], got {sp_1024:.2f}"

    geos = [profile_resolver.sample_archival_page_geometry(1000 + i) for i in range(400)]
    land_frac = sum(1 for w, h, _ in geos if w > h) / float(len(geos))
    large_frac = sum(1 for _, _, p in geos if p in profile_resolver.LARGE_ARCHIVAL_LAYOUT_PROFILES or p == "fair_copy_8") / float(len(geos))
    assert 0.28 <= land_frac <= 0.44, f"Expected landscape_frac in [0.28, 0.44], got {land_frac:.3f}"
    # v0.10.10: trimmed large_scale_prob from 0.28 -> 0.11 to eliminate archival sp@1024 overshoot
    assert 0.06 <= large_frac <= 0.18, f"Expected large_scale_frac in [0.06, 0.18], got {large_frac:.3f}"


def test_warm_iron_gall_ink_lowers_ink_paper_chroma_diff() -> None:
    """apply_scan_ink_profile produces oxidized warm iron-gall ink (R>G>B) closer to rag paper chroma."""
    ink_ybs: list[float] = []
    chroma_diffs: list[float] = []
    for i in range(25):
        st = profile_resolver.apply_scan_ink_profile(
            {"name": f"ig_{i}", "era": "classical", "ink_rgb": (0.28, 0.22, 0.16), "staff_ink_rgb": (0.45, 0.38, 0.30)},
            bold=0.70,
        )
        ir, ig, ib = st["ink_rgb"]
        pr, pg, pb = st["paper_rgb"]
        sr, sg, sb = st["staff_ink_rgb"]
        assert ir > ig > ib, f"Expected warm oxidized iron-gall ink R>G>B, got {(ir, ig, ib)}"
        assert sr > sg > sb, f"Expected warm rastrum staff ink R>G>B, got {(sr, sg, sb)}"
        assert 0.06 <= (0.299 * ir + 0.587 * ig + 0.114 * ib) <= 0.29
        ink_yb = 0.5 * (ir + ig) - ib
        paper_yb = 0.5 * (pr + pg) - pb
        ink_ybs.append(ink_yb)
        chroma_diffs.append(paper_yb - ink_yb)

    assert float(np.mean(ink_ybs)) > 0.045, f"Expected warm oxidized ink_yb > 0.045, got {np.mean(ink_ybs):.4f}"
    assert float(np.mean(chroma_diffs)) < 0.135, f"Expected lower ink-paper chroma diff, got {np.mean(chroma_diffs):.4f}"


def test_softer_optical_psf_and_organic_staff_density() -> None:
    """Softer flatbed PSF (sigma=0.78) lowers edge acutance while organic staff lines show natural density modulation."""
    rng_p = np.random.default_rng(3)
    buf_sharp = np.clip(
        np.array([0.90, 0.84, 0.71], dtype=np.float32)[None, None, :]
        + rng_p.normal(0.0, 0.012, size=(128, 256, 1)).astype(np.float32),
        0.0,
        1.0,
    )
    for k in range(5):
        y = 32 + k * 14
        buf_sharp[y : y + 2, 16:240, :] = np.array([0.15, 0.11, 0.06], dtype=np.float32)

    buf_mid = buf_sharp.copy()
    renderer._apply_optical_scanner_mtf(buf_mid, sigma=0.58, grain_sigma=0.010, rng=np.random.default_rng(7))
    buf_soft = buf_sharp.copy()
    renderer._apply_optical_scanner_mtf(buf_soft, sigma=0.78, grain_sigma=0.015, rng=np.random.default_rng(7))

    def _acutance(arr: np.ndarray) -> float:
        im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        return float(realism_bench.extract_patch_micro_physics(im)[3])  # edge_acutance_95_50

    assert _acutance(buf_soft) < _acutance(buf_mid)
    # Staff lines remain dark and clearly legible
    for k in range(5):
        y = 32 + k * 14
        assert float(buf_soft[y : y + 2, 32:224, 1].min()) < 0.42

    # Organic along-line ink-density variation on non-pre-ruled staff line
    c_org = stroke_engine.StrokeCanvas(320, 64, (0.90, 0.85, 0.74), rng=np.random.default_rng(19))
    stroke_engine.draw_staff_line(
        c_org,
        16.0,
        304.0,
        lambda x: np.full_like(np.asarray(x, dtype=np.float64), 32.0),
        (0.18, 0.13, 0.08),
        1.8,
        {"staff_pre_ruled": False, "wobble_px": 0.0, "tremor_px": 0.0, "pressure_var": 0.0, "ink_dropout": 0.0, "grain_strength": 0.0},
    )
    center_row = c_org.buf[32, 32:288, 1]
    assert float(center_row.std()) > 0.012, f"Expected organic staff-line density modulation, got std={center_row.std():.4f}"


def test_probe_c5_patch_layout_anisotropy_integration(tmp_path: Path) -> None:
    """Probe C5 extracts 6 finite layout/anisotropy features while keeping C/C2/C3/C4/C_all contracts intact."""
    assert len(realism_bench.PATCH_LAYOUT_ANISOTROPY_FEATURE_SPEC) == 6
    assert len(realism_bench.COMBINED_MULTI_PROBE_FEATURE_SPEC) == 83

    real_dir = tmp_path / "real"
    sim_dir = tmp_path / "sim"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    sim_dir.mkdir()

    def _make_page(path: Path, size: tuple[int, int], sp: int, diagonal_density: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        w, h = size
        arr = np.clip(230 + rng.integers(-5, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for sys_y in range(36, h - 50, max(54, sp * 7)):
            for li in range(5):
                draw.line([(20, sys_y + li * sp), (w - 20, sys_y + li * sp)], fill=(42, 34, 24), width=1)
            for k in range(diagonal_density):
                x = 28 + (k * 23) % max(40, w - 56)
                y = sys_y + (k % 4) * sp
                draw.line([(x - 6, y + 6), (x + 6, y - 6)], fill=(30, 24, 18), width=2)
        im.save(path)

    for i in range(6):
        _make_page(real_dir / f"msreal{i}_p0.png", (380, 280), sp=10, diagonal_density=16, seed=10 + i)
        _make_page(sim_dir / f"mssim{i}_p0.png", (280, 380), sp=7, diagonal_density=4, seed=100 + i)

    v = realism_bench.extract_patch_layout_anisotropy(
        Image.open(real_dir / "msreal0_p0.png"),
        page_aspect_ratio=380.0 / 280.0,
        page_sp_1024=10.0,
    )
    assert v.shape == (6,)
    assert np.all(np.isfinite(v))
    assert v[4] > 0.25  # log(380/280) > 0.30
    assert abs(v[5] - 10.0) < 1e-6

    report = realism_bench.run_realism_benchmark(
        real_dir=real_dir,
        sim_dir=sim_dir,
        out_dir=out_dir,
        max_pages=6,
        patches_per_page=2,
        patch_size=64,
        fullpage_size=64,
        max_dim=256,
        epochs=1,
        folds=2,
        batch_size=4,
        device="cpu",
        top_k_gradcam=0,
        seed=42,
        patch_views=[],
        skip_fullpage=True,
    )
    assert "patch_layout_anisotropy" in report["probes"]
    c5 = report["probes"]["patch_layout_anisotropy"]
    assert c5["embedding_dim"] == 6
    assert 0.0 <= c5["roc_auc"] <= 1.0
    assert "auc_patch_layout_anisotropy" in report["summary"]
    assert "std_fd_patch_layout_anisotropy" in report["summary"]
    assert "knn_coverage_layout_anisotropy" in report["summary"]
    assert report["probes"]["combined_multi_probe"]["embedding_dim"] == 83
