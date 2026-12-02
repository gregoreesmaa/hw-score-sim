"""Unit tests for v0.10.11 archival sp centering, broadened paper/ink chroma variance, and stroke/edge balance."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from hw_score_sim import modern_presets, profile_resolver, renderer
from hw_score_sim.musescore_compat import parse_score


def _write_score(path: Path, n_measures: int = 28) -> Path:
    ms = []
    for m in range(n_measures):
        attrs = (
            "<attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 0
            else ""
        )
        ms.append(
            f'<measure number="{m + 1}">{attrs}'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">end</beam></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            '<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>'
            "</measure>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(ms)}</part></score-partwise>',
        encoding="utf-8",
    )
    return path


def test_v01011_archival_sp_centered_with_full_tail(tmp_path: Path) -> None:
    """Archival da_spdiv centers sp@1024 p50 around ~6.2-8.2px while preserving the large-scale upper tail."""
    score = parse_score(_write_score(tmp_path / "s.musicxml"))
    sps = []
    for i in range(120):
        pw, ph, lay = profile_resolver.sample_archival_page_geometry(11000 + i)
        st = profile_resolver.apply_dense_archival_profile(
            {"name": f"v01011_sp_{i:03d}", "era": "classical"},
            layout_profile=lay,
        )
        syss = renderer.layout_score_pages(score, page_w=pw, page_h=ph, style=st, rng=random.Random(200 + i))
        if syss and syss[0].staves:
            sps.append(float(syss[0].staves[0].sp) * (1024.0 / float(max(pw, ph))))
    arr = np.asarray(sps)
    assert 6.0 <= float(np.median(arr)) <= 8.5
    assert float(np.percentile(arr, 10)) <= 6.2
    assert float(np.percentile(arr, 90)) >= 9.5


def test_v01011_broadened_paper_and_ink_chroma_variance() -> None:
    """Both archival and modern presets span wide paper_yb, paper_rg, and ink-paper chroma spread."""
    arch_yb, arch_rg, arch_diff = [], [], []
    for i in range(250):
        st = profile_resolver.apply_scan_ink_profile({"name": f"v01011_c_{i:03d}", "era": "classical"})
        pr, pg, pb = st["paper_rgb"]
        ir, ig, ib = st["ink_rgb"]
        pyb = 0.5 * (pr + pg) - pb
        iyb = 0.5 * (ir + ig) - ib
        arch_yb.append(pyb)
        arch_rg.append(pr - pg)
        arch_diff.append(pyb - iyb)
    assert float(np.std(arch_yb)) >= 0.045
    assert float(np.std(arch_rg)) >= 0.024
    assert float(np.std(arch_diff)) >= 0.038
    assert float(np.mean(arch_yb)) >= 0.105

    mod_yb, mod_rg = [], []
    for i in range(250):
        st = modern_presets.sample_modern_preset(seed=6000 + i, jitter=True)
        pr, pg, pb = st["paper_rgb"]
        mod_yb.append(0.5 * (pr + pg) - pb)
        mod_rg.append(pr - pg)
    assert float(np.std(mod_yb)) >= 0.048
    assert float(np.std(mod_rg)) >= 0.025
    assert float(np.percentile(mod_yb, 90)) >= 0.145


def test_v01011_fuller_stroke_mass_and_softer_edge_crispness() -> None:
    """Archival and modern styles increase stroke/staff mass while capping extreme edge_crispness."""
    crisps, slws, strokes = [], [], []
    for i in range(100):
        st = profile_resolver.apply_scan_ink_profile({"name": f"v01011_e_{i:03d}", "era": "classical"})
        crisps.append(float(st["edge_crispness"]))
        slws.append(float(st["staff_line_width_ratio"]))
        strokes.append(float(st["stroke_scale"]))
    assert max(crisps) <= 0.56
    assert float(np.mean(slws)) >= 0.100
    assert float(np.mean(strokes)) >= 1.25

    mod_crisps = [float(modern_presets.sample_modern_preset(seed=7000 + i, jitter=True)["edge_crispness"]) for i in range(100)]
    assert min(mod_crisps) >= 0.16 and max(mod_crisps) <= 0.50
