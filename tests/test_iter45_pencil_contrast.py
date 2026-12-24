"""CPU unit tests for iter45-05 (F-09.4): bidirectional dark-staff / faint-pencil contrast."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import (
    HAIRLINE_INK_MODES,
    apply_hairline_ink_profile,
    render_score_handwritten,
)

_MINI_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _mean_rgb(rgb: tuple[float, ...]) -> float:
    return float(sum(rgb[:3]) / 3.0)


def test_dark_staff_faint_pencil_registered_and_bidirectional() -> None:
    assert "dark_staff_faint_pencil" in HAIRLINE_INK_MODES

    styles = [
        {"name": f"pad_{i}", "era": era, "scan_ink_profile": 0.7}
        for i, era in enumerate(("modern", "contemporary", "romantic", "classical", "baroque"))
    ]
    for clean_paper in (False, True):
        for base in styles:
            snap = dict(base)
            st = apply_hairline_ink_profile(
                base,
                mode="dark_staff_faint_pencil",
                clean_paper=clean_paper,
            )
            assert base == snap
            assert st["hairline_ink_mode"] == "dark_staff_faint_pencil"
            assert "scan_ink_profile" not in st
            assert st["staff_line_weight_profile"] == "uniform"
            assert st["bleed_through"] == 0.0
            assert st["verso_bleed_strength"] == 0.0
            assert st["verso_bleed_alpha"] is None
            assert "iron_gall_corrosion_prob" not in st

            staff_rgb = st["staff_ink_rgb"]
            note_rgb = st["ink_rgb"]
            assert _mean_rgb(staff_rgb) < _mean_rgb(note_rgb), (
                f"Expected darker staves than pencil notes: staff={staff_rgb}, ink={note_rgb}"
            )
            for c in staff_rgb:
                assert 35.0 / 255.0 - 1e-3 <= c <= 75.0 / 255.0 + 1e-3, f"staff_rgb={staff_rgb}"
            for c in note_rgb:
                assert 115.0 / 255.0 - 1e-3 <= c <= 165.0 / 255.0 + 1e-3, f"ink_rgb={note_rgb}"

    # Verify bidirectional contrast relative to existing light-staff modes
    ref = {"name": "cmp_style", "era": "romantic"}
    for light_staff_mode in ("faint_sepia", "pencil_hairline", "faint_sepia_bleed"):
        st_light = apply_hairline_ink_profile(ref, mode=light_staff_mode)
        assert _mean_rgb(st_light["staff_ink_rgb"]) > _mean_rgb(st_light["ink_rgb"])
    st_dark = apply_hairline_ink_profile(ref, mode="dark_staff_faint_pencil")
    assert _mean_rgb(st_dark["staff_ink_rgb"]) < _mean_rgb(st_dark["ink_rgb"])


def test_dark_staff_faint_pencil_deterministic_and_varied() -> None:
    base = {"name": "det_pad", "era": "modern"}
    a = apply_hairline_ink_profile(base, mode="dark_staff_faint_pencil")
    b = apply_hairline_ink_profile(base, mode="dark_staff_faint_pencil")
    assert a == b

    tones = {
        (
            apply_hairline_ink_profile({"name": f"var_{i}", "era": "modern"}, mode="dark_staff_faint_pencil")["staff_ink_rgb"],
            apply_hairline_ink_profile({"name": f"var_{i}", "era": "modern"}, mode="dark_staff_faint_pencil")["ink_rgb"],
        )
        for i in range(8)
    }
    assert len(tones) > 1


def test_render_score_handwritten_dark_staff_faint_pencil(tmp_path: Path) -> None:
    xml_path = tmp_path / "mini.musicxml"
    xml_path.write_text(_MINI_MUSICXML, encoding="utf-8")

    out1 = tmp_path / "dsfp_1.png"
    out2 = tmp_path / "dsfp_2.png"

    gt1 = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        out1,
        seed=45,
        page_w=1000,
        page_h=1200,
        ink_contrast_mode="dark_staff_faint_pencil",
    )
    gt2 = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        out2,
        seed=45,
        page_w=1000,
        page_h=1200,
        ink_contrast_mode="dark_staff_faint_pencil",
    )

    assert gt1["hairline_ink_mode"] == "dark_staff_faint_pencil"
    assert gt2["hairline_ink_mode"] == "dark_staff_faint_pencil"
    assert out1.exists() and out1.stat().st_size > 0
    assert out2.exists() and out2.stat().st_size > 0

    arr1 = np.asarray(Image.open(out1).convert("RGB"), dtype=np.uint8)
    arr2 = np.asarray(Image.open(out2).convert("RGB"), dtype=np.uint8)
    assert np.array_equal(arr1, arr2)

    gray = 0.299 * arr1[:, :, 0] + 0.587 * arr1[:, :, 1] + 0.114 * arr1[:, :, 2]
    h, w = gray.shape
    interior = gray[int(h * 0.10) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
    # Dark pre-printed staff pixels exist and are substantially darker than paper median
    p50 = float(np.percentile(interior, 50))
    p_min = float(np.min(interior))
    assert p50 > 180.0
    assert p_min < 120.0
    assert np.count_nonzero(interior < 100.0) > 100
    # Faint pencil region should also exist between dark staves and paper background
    assert np.count_nonzero((interior >= 115.0) & (interior <= 185.0)) > 100
