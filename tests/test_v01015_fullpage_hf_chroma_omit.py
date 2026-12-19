"""Regression tests for v0.10.15 full-leaf preruling, archival binding guard, CCD HF tooth, archival ink chroma & dense omitted-clef realism."""
from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from PIL import Image

from hw_score_sim import modern_presets, profile_resolver, renderer, styles


def _make_two_part_xml(n_measures: int = 16) -> str:
    bars_p1 = []
    bars_p2 = []
    for m in range(1, n_measures + 1):
        attrs_p1 = (
            "<attributes><divisions>1</divisions><key><fifths>2</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        attrs_p2 = (
            "<attributes><divisions>1</divisions><key><fifths>2</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>F</sign><line>4</line></clef></attributes>"
            if m == 1
            else ""
        )
        notes_p1 = "".join(
            "<note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>"
            for _ in range(4)
        )
        notes_p2 = "".join(
            "<note><pitch><step>D</step><octave>3</octave></pitch><duration>1</duration><type>quarter</type></note>"
            for _ in range(4)
        )
        bars_p1.append(f'<measure number="{m}">{attrs_p1}{notes_p1}</measure>')
        bars_p2.append(f'<measure number="{m}">{attrs_p2}{notes_p2}</measure>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list>'
        '<score-part id="P1"><part-name>Violin</part-name></score-part>'
        '<score-part id="P2"><part-name>Cello</part-name></score-part>'
        '</part-list>'
        f'<part id="P1">{"".join(bars_p1)}</part>'
        f'<part id="P2">{"".join(bars_p2)}</part>'
        '</score-partwise>'
    )


def test_v01015_prerule_fills_full_leaf_without_orphan_blank_staff(tmp_path: Path) -> None:
    """When blank_prerule_prob triggers on a short score, pre-ruled blank staves fill down to the bottom margin."""
    xml_path = tmp_path / "short.musicxml"
    xml_path.write_text(_make_two_part_xml(4), encoding="utf-8")
    st = modern_presets.get_modern_preset("modern_pencil_hb", jitter=False)
    st["blank_prerule_prob"] = 1.0
    out_png = tmp_path / "short.png"
    gt = renderer.render_score_handwritten(xml_path, st, out_png, seed=15, page_w=1650, page_h=2200)
    blank = [s for s in gt["systems"] if s["is_blank_prerule"]]
    assert len(blank) >= 4, f"Expected full-leaf pre-ruled blank staves (>=4), got {len(blank)}"


def test_v01015_archival_profiles_force_paper_binding_mode_none() -> None:
    """Archival layout and scan-ink profiles never leak modern 3-hole punch or wire-spiral bindings."""
    base = {"name": "arch15_bind", "era": "classical", "paper_binding_mode": "three_hole_punch"}
    st_da = profile_resolver.apply_dense_archival_profile(base, layout_profile="dense_quartet")
    st_dl = profile_resolver.apply_dense_landscape_profile(base)
    st_si = profile_resolver.apply_scan_ink_profile(base)
    assert st_da["paper_binding_mode"] == "none"
    assert st_dl["paper_binding_mode"] == "none"
    assert st_si["paper_binding_mode"] == "none"


def test_v01015_vertically_hp_ccd_tooth_and_modern_psf_jitter() -> None:
    """Vertically high-passed CCD scanline tooth lifts paper_grain_aniso while keeping ink_std > 1.8*paper_std."""
    buf = np.full((384, 384, 3), 0.90, dtype=np.float32)
    buf[110:260, 60:324, :] = 0.14
    renderer._apply_optical_scanner_mtf(
        buf,
        sigma=0.64,
        grain_sigma=0.014,
        rng=np.random.default_rng(1515),
        laid_wire_amp=0.010,
    )
    ink_std = float(buf[130:240, 80:300, 0].std())
    paper_std = float(buf[8:90, 8:376, 0].std())
    assert ink_std > paper_std * 1.8, f"Expected ink_std > 1.8*paper_std, got {ink_std:.4f} vs {paper_std:.4f}"

    # After 2x Lanczos downsampling (matching 1024px evaluation scale), vertically-HP CCD tooth
    # produces strong positive horizontal-vs-vertical paper grain anisotropy (pdy > pdx).
    im_ds = Image.fromarray((np.clip(buf[8:100, 8:376, :], 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB").resize(
        (184, 46), Image.Resampling.LANCZOS
    )
    paper_patch = np.asarray(im_ds, dtype=np.float32)[:, :, 0] / 255.0
    p_dx = float(np.abs(paper_patch[:, 1:] - paper_patch[:, :-1]).mean())
    p_dy = float(np.abs(paper_patch[1:, :] - paper_patch[:-1, :]).mean())
    aniso = (p_dy - p_dx) / (p_dy + p_dx + 1e-6)
    assert aniso > 0.05, f"Expected positive paper grain anisotropy at eval scale (pdy > pdx), got {aniso:.4f}"

    psfs = [float(modern_presets.sample_modern_preset(seed=1500 + s, jitter=True)["optical_psf_sigma"]) for s in range(60)]
    assert max(psfs) - min(psfs) >= 0.20


def test_v01015_archival_ink_warmth_and_dense_omitted_clef_realism(tmp_path: Path) -> None:
    """Archival scan-ink warms oxidized iron-gall ink chroma; dense_quartet defaults to high System 2+ clef omission."""
    ink_ybs = []
    for i in range(60):
        st = profile_resolver.apply_scan_ink_profile({"name": f"arch15_ink_{i:03d}", "era": "classical"})
        r, g, b = st["ink_rgb"]
        ink_ybs.append(0.5 * (r + g) - b)
    assert float(np.mean(ink_ybs)) >= 0.085, f"Expected warmer oxidized iron-gall ink_yb >= 0.085, got {np.mean(ink_ybs):.4f}"

    base_q = styles.get_style("mozart_flowing_cursive")
    st_q = profile_resolver.apply_dense_archival_profile(base_q, layout_profile="dense_quartet")
    assert float(st_q["omit_cont_header_prob"]) == 0.0
    st_q_override = profile_resolver.apply_dense_archival_profile(
        {**base_q, "omit_cont_header_prob": 0.65},
        layout_profile="dense_quartet",
    )
    assert float(st_q_override["omit_cont_header_prob"]) == 0.65

    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_make_two_part_xml(24), encoding="utf-8")
    out_png = tmp_path / "q.png"
    gt = renderer.render_score_handwritten(
        xml_path,
        st_q,
        out_png,
        seed=42,
        page_w=2200,
        page_h=1650,
        omit_cont_header_prob=1.0,
    )
    assert gt["omit_cont_header"] is True
    active = [s for s in gt["systems"] if not s["is_blank_prerule"]]
    assert len(active) >= 2
    assert Image.open(out_png).size == (2200, 1650)
