"""Unit and end-to-end render tests for the opt-in 20c/21c modern presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import modern_presets as mp
from hw_score_sim.styles import SCRIBE_STYLES, get_style

_MINI_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">begin</beam></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">end</beam></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>
"""


def test_registry_contains_all_five_presets() -> None:
    expected = (
        "modern_pencil_hb",
        "modern_ballpoint_blue",
        "modern_ballpoint_black",
        "modern_fineliner_jazz",
        "modern_rehearsal_annotated",
        "modern_tablet_stylus",
        "jazz_leadsheet",
        "gel_pen",
        "student_notebook",
    )
    assert mp.list_modern_presets() == expected
    assert tuple(mp.MODERN_PRESETS.keys()) == expected
    with pytest.raises(KeyError):
        mp.get_modern_preset("nonexistent_preset")


def test_archival_defaults_untouched() -> None:
    archival_before = get_style("baroque_quill_neat")
    _ = mp.get_modern_preset("modern_ballpoint_blue", seed=123, jitter=True)
    _ = mp.apply_modern_preset("baroque_quill_neat", "modern_pencil_hb")
    archival_after = get_style("baroque_quill_neat")
    assert archival_before == archival_after
    for name in mp.MODERN_PRESET_NAMES:
        assert name not in SCRIBE_STYLES


def test_preset_physical_invariants() -> None:
    pencil = mp.get_modern_preset("modern_pencil_hb")
    assert pencil["grain_strength"] >= 0.45
    assert pencil["eraser_smudge_prob"] >= 0.30
    assert 0.25 <= pencil["ink_rgb"][0] <= 0.45
    assert pencil["historical_clean"] is False
    assert pencil["rastrum_wobble"] == 0.0

    blue = mp.get_modern_preset("modern_ballpoint_blue")
    r, g, b = blue["ink_rgb"]
    assert b > g > r
    assert 0.10 <= r <= 0.17 and 0.20 <= g <= 0.31 and 0.46 <= b <= 0.63
    sr, sg, sb = blue["staff_ink_rgb"]
    assert abs(sr - sb) < 0.03 and 0.38 <= sr <= 0.54  # softened mid-dark gray printed staff lines
    assert blue["nib_min_ratio"] >= 0.85

    black = mp.get_modern_preset("modern_ballpoint_black")
    assert black["paper_binding_mode"] == "wire_spiral_left"
    assert 0.90 <= min(black["paper_rgb"]) <= 0.96
    assert black["nib_min_ratio"] >= 0.88

    jazz = mp.get_modern_preset("modern_fineliner_jazz")
    assert jazz["stroke_scale"] >= 1.25
    assert jazz["beam_archetype"] == "thick_marker"
    assert jazz["annotation_persona"] == "jazz_realbook_chart"

    reh = mp.get_modern_preset("modern_rehearsal_annotated")
    assert reh["annotation_persona"] == "orchestral_conductor"
    # VARIANCE.md §5.2: zero decorative non-GT text overlays by default across all presets
    assert reh["overlay_density"] == 0.0
    assert reh["margin_annotations_prob"] == 0.0


def test_deterministic_jitter_and_sampling() -> None:
    a = mp.get_modern_preset("modern_ballpoint_blue", seed=77, jitter=True)
    b = mp.get_modern_preset("modern_ballpoint_blue", seed=77, jitter=True)
    c = mp.get_modern_preset("modern_ballpoint_blue", seed=78, jitter=True)
    assert a == b
    assert a["ink_rgb"] != c["ink_rgb"]

    s1 = mp.sample_modern_preset(seed=99, jitter=True)
    s2 = mp.sample_modern_preset(seed=99, jitter=True)
    assert s1 == s2
    assert s1["modern_preset"] in mp.MODERN_PRESET_NAMES

    # Verify all 5 presets reachable across seeds
    seen = {mp.sample_modern_preset(seed=i, jitter=True)["modern_preset"] for i in range(60)}
    assert seen == set(mp.MODERN_PRESET_NAMES)


def test_render_all_five_presets_end_to_end(tmp_path: Path) -> None:
    score_xml = tmp_path / "mini.musicxml"
    score_xml.write_text(_MINI_MUSICXML, encoding="utf-8")

    blue_excess_by_preset = {}
    for idx, preset in enumerate(mp.MODERN_PRESET_NAMES):
        out_png = tmp_path / f"{preset}.png"
        gt = mp.render_modern_score(
            score_path=score_xml,
            preset_name=preset,
            out_png=out_png,
            seed=100 + idx,
            page_w=1000,
            page_h=1300,
            jitter=True,
        )
        assert out_png.is_file()
        assert out_png.with_suffix(".json").is_file()
        assert gt["modern_preset"] == preset
        assert len(gt["systems"]) >= 1

        arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
        assert arr.shape == (1300, 1000, 3)
        # Paper background should remain bright modern paper
        assert float(np.percentile(arr, 85)) > 0.80
        # Measure blue chroma on non-paper ink pixels (interior crop excludes darkened vignette corners)
        interior = arr[80:-80, 80:-80, :]
        lum = 0.299 * interior[:, :, 0] + 0.587 * interior[:, :, 1] + 0.114 * interior[:, :, 2]
        ink_mask = lum < 0.58
        assert int(ink_mask.sum()) > 500
        blue_excess_by_preset[preset] = float(np.mean(interior[:, :, 2][ink_mask] - interior[:, :, 0][ink_mask]))

    # Blue ballpoint must have noticeably stronger blue-over-red ink chroma than black ballpoint
    assert blue_excess_by_preset["modern_ballpoint_blue"] > blue_excess_by_preset["modern_ballpoint_black"] + 0.05
