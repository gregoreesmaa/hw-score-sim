"""Regression tests for 5-reviewer audit P0/P1 improvements (visual realism, MusicXML, VARIANCE v4, perf, packaging)."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest

import hw_score_sim as hss
from hw_score_sim import (
    cli,
    ml_export,
    modern_presets,
    musescore_compat,
    profile_resolver,
    renderer,
    stroke_engine,
    structural_glyphs,
    unicode_text,
)


def test_multiply_compositing_darkens_crossings_and_never_lightens() -> None:
    """Optical-density multiply compositing darkens at crossings and never lightens darker ink."""
    bg = (0.96, 0.94, 0.90)
    canvas = stroke_engine.StrokeCanvas(32, 32, bg, rng=np.random.default_rng(7))
    ink = np.array([0.30, 0.28, 0.25], dtype=np.float32)
    alpha = np.full((16, 16), 0.75, dtype=np.float32)

    canvas.composite_patch(8, 8, 24, 24, alpha, ink)
    after_one = canvas.buf[16, 16].copy()
    assert float(after_one.mean()) < float(np.mean(bg))

    # Second stroke crossing over the first must darken further
    canvas.composite_patch(8, 8, 24, 24, alpha, ink)
    after_two = canvas.buf[16, 16].copy()
    assert float(after_two.mean()) < float(after_one.mean())

    # Local patch with brighter local_ink (e.g. pool_mod > 0) must still NEVER lighten darker dst
    brighter_local = np.full((16, 16, 3), 0.55, dtype=np.float32)
    canvas.composite_local_patch(8, 8, 24, 24, alpha, brighter_local, ink)
    after_pool = canvas.buf[16, 16].copy()
    assert np.all(after_pool <= after_two + 1e-6)


def test_dark_mode_tablet_and_whiteout_still_overblend() -> None:
    """Light ink on dark-mode tablet and opaque whiteout still brighten underlying pixels."""
    dark_canvas = stroke_engine.StrokeCanvas(16, 16, (0.07, 0.07, 0.07), rng=np.random.default_rng(1))
    light_ink = np.array([0.92, 0.92, 0.94], dtype=np.float32)
    dark_canvas.composite_patch(0, 0, 16, 16, np.ones((16, 16), dtype=np.float32), light_ink)
    assert float(dark_canvas.buf[8, 8].mean()) > 0.85

    paper_canvas = stroke_engine.StrokeCanvas(16, 16, (0.95, 0.93, 0.90), rng=np.random.default_rng(2))
    paper_canvas.buf[4:12, 4:12] = 0.15
    whiteout = np.array([0.97, 0.96, 0.95], dtype=np.float32)
    paper_canvas.composite_patch(4, 4, 12, 12, np.ones((8, 8), dtype=np.float32), whiteout)
    assert float(paper_canvas.buf[8, 8].mean()) > 0.90


def test_pooling_patch_varies_across_page_seeds_and_is_deterministic() -> None:
    """get_pooling_patch mixes instance RNG salt so same-sized pages don't clone pooling."""
    c1 = stroke_engine.StrokeCanvas(256, 256, (0.95, 0.93, 0.89), rng=np.random.default_rng(101), non_periodic_tile=True)
    c2 = stroke_engine.StrokeCanvas(256, 256, (0.95, 0.93, 0.89), rng=np.random.default_rng(101), non_periodic_tile=True)
    c3 = stroke_engine.StrokeCanvas(256, 256, (0.95, 0.93, 0.89), rng=np.random.default_rng(202), non_periodic_tile=True)

    p1 = c1.get_pooling_patch(0, 0, 256, 256)
    p2 = c2.get_pooling_patch(0, 0, 256, 256)
    p3 = c3.get_pooling_patch(0, 0, 256, 256)
    np.testing.assert_array_equal(p1, p2)
    assert not np.allclose(p1, p3)


def test_gapped_broken_bar_varies_across_rng_seeds() -> None:
    """gapped_broken_bar uses RNG-varied gap positions rather than fixed fractions."""
    style = {"stroke_scale": 1.0, "grain_strength": 0.0, "ink_pooling": 0.0}
    imgs = []
    for seed in (11, 22):
        c = stroke_engine.StrokeCanvas(80, 160, (1.0, 1.0, 1.0), rng=np.random.default_rng(seed))
        structural_glyphs.draw_barline_variant(
            c, 40.0, 20.0, 140.0, 20.0, "single", "gapped_broken_bar", style, np.random.default_rng(seed)
        )
        imgs.append(c.buf.copy())
    assert not np.allclose(imgs[0], imgs[1])


def test_staggered_chord_accidental_placer_prevents_overlaps_and_anchors_left() -> None:
    """Chord accidentals within 2nds-6ths stagger into distinct columns anchored left of min(xs_note)."""
    eff_sp = 20.0
    # 3 notes forming a tight cluster (2nd + 3rd: y = 100, 110, 120)
    ys = [100.0, 110.0, 120.0]
    anchor_x = 180.0  # e.g. left-nudged second notehead
    xs = renderer._compute_staggered_accidental_xs(ys, anchor_x, eff_sp, base_offset_sp=1.15)
    assert len(xs) == 3
    # All accidentals must be strictly left of anchor_x
    assert all(x < anchor_x - eff_sp * 1.0 for x in xs)
    # All 3 are within < 2.55*eff_sp vertically, so they must occupy 3 distinct x columns
    assert len({round(x, 2) for x in xs}) == 3

    # Octave apart (y = 100 and y = 170 => 3.5*eff_sp >= 2.55*eff_sp) can share column 0
    xs_oct = renderer._compute_staggered_accidental_xs([100.0, 170.0], anchor_x, eff_sp, base_offset_sp=1.15)
    assert abs(xs_oct[0] - xs_oct[1]) < 1e-6


def test_multiple_rest_collapse_preserves_furniture(tmp_path: pathlib.Path) -> None:
    """<multiple-rest>4</multiple-rest> collapses 3 trailing whole-rest bars and preserves tempo/rehearsal/barline."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <direction><direction-type><rehearsal>A</rehearsal></direction-type></direction>
      <direction><direction-type><words>Allegro</words></direction-type></direction>
      <note><rest measure="yes"/><duration>4</duration></note>
    </measure>
    <measure number="2"><note><rest measure="yes"/><duration>4</duration></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>4</duration></note></measure>
    <measure number="4">
      <note><rest measure="yes"/><duration>4</duration></note>
      <barline location="right"><bar-style>light-light</bar-style></barline>
    </measure>
    <measure number="5">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "mrest.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(p)
    measures = score.parts[0].measures
    assert len(measures) == 2
    assert measures[0].multi_bar_rest == 4
    assert measures[0].barline == "double"
    assert any(r.text == "A" for r in measures[0].rehearsals)
    assert any("Allegro" in t.text for t in measures[0].tempos)
    assert measures[1].number == 5


def test_per_staff_voice_normalization_remaps_5_to_8(tmp_path: pathlib.Path) -> None:
    """Staff 2 voices 5..8 remap cleanly into 1..4 instead of collapsing into voice 4."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>4</duration><voice>6</voice><type>whole</type><staff>2</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>7</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "piano_voices.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(p)
    lh_voices = [ev.voice for ev in score.parts[1].measures[0].events]
    assert lh_voices == [1, 2, 3]


def test_implicit_time_modification_tuplet_auto_closes(tmp_path: pathlib.Path) -> None:
    """Implicit <time-modification> tuplets auto-close when <time-modification> stops."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>6</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "imp_tuplet.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = musescore_compat.parse_score(p)
    evs = score.parts[0].measures[0].events
    assert len(evs) == 4
    assert evs[0].tuplet_pos == "start"
    assert evs[1].tuplet_pos == "middle"
    assert evs[2].tuplet_pos == "stop"
    assert evs[3].tuplet_id is None
    assert evs[3].tuplet_pos is None


def test_variance_v4_crossout_caps_and_24_staves() -> None:
    """scratch_out_prob and in_bar_crossout_prob are capped <= 0.06 and target_staves reaches 24."""
    base = hss.get_style("beethoven_late_sketchbook")
    hist = profile_resolver.apply_historical_era_profile(base)
    assert hist["scratch_out_prob"] <= 0.06
    assert hist["in_bar_crossout_prob"] <= 0.06

    dense = profile_resolver.apply_dense_archival_profile(base, target_staves=24)
    assert dense["target_staves_per_page"] == 24
    assert float(dense.get("in_bar_crossout_prob", 0.0)) <= 0.06

    draft = dict(base)
    draft.pop("scratch_out_prob", None)
    draft.pop("in_bar_crossout_prob", None)
    draft.update({"name": "draft_test", "era": "romantic", "writing_medium": "autograph_sketch", "difficulty_tier": 5})
    resolved = profile_resolver.resolve_page_and_expressive_profile(draft)
    assert resolved["scratch_out_prob"] <= 0.06
    assert resolved["in_bar_crossout_prob"] <= 0.06


def test_eink_paper_tone_and_post_resolution_hw_meta(tmp_path: pathlib.Path) -> None:
    """eink_gray is classified as cool_gray (not bright_white) and render_sample uses post-resolution metadata."""
    tone = ml_export._infer_paper_tone(
        {},
        {"paper_rgb": (0.949, 0.949, 0.9333), "substrate": "eink_gray"},
        "eink_gray",
    )
    assert tone == "cool_gray"

    xml_p = tmp_path / "mini.musicxml"
    xml_p.write_text(cli.SHOWCASE_MUSICXML, encoding="utf-8")
    sample = ml_export.render_sample(xml_p, "beethoven_late_sketchbook", seed=7, page_w=800, page_h=1000)
    assert sample.meta["style_metadata"].get("non_periodic_tile") is True
    assert sample.meta["hw_meta"]["substrate"] != ""


def test_unicode_font_index_sorted_and_script_filtered() -> None:
    """Font index is deterministic, Latin/Cyrillic excludes CJK fonts, and full-cluster cmap works."""
    latin_fonts = unicode_text.permute_script_fonts("latin", seed=42, strict_open_fonts=True)
    cyr_fonts = unicode_text.permute_script_fonts("cyrillic", seed=42, strict_open_fonts=True)
    for fn in latin_fonts + cyr_fonts:
        assert not any(tok in fn for tok in ("kurenaido", "mashanzheng", "nanumpen")), f"CJK font leaked: {fn}"

    res = unicode_text.resolve_font_for_text("Привет", "cyrillic", seed=42, strict_open_fonts=True)
    assert res is not None
    cmap = unicode_text.read_sfnt_cmap(res[0], res[1])
    assert all(ord(ch) in cmap for ch in "Привет")


def test_modern_preset_jitter_tails() -> None:
    """_jitter_preset reaches wider slant_deg, chisel nib_min_ratio, and wider stroke_scale."""
    slants, nmrs, scales = [], [], []
    for seed in range(200):
        st = modern_presets.get_modern_preset("modern_ballpoint_blue", seed=seed, jitter=True)
        slants.append(float(st["slant_deg"]))
        nmrs.append(float(st["nib_min_ratio"]))
        scales.append(float(st["stroke_scale"]))
    assert min(slants) < -16.5 and max(slants) > 20.5
    assert min(nmrs) < 0.55
    assert min(scales) < 0.78 or max(scales) > 1.20


def test_parse_score_lru_cache_returns_independent_copies(tmp_path: pathlib.Path) -> None:
    """Mutating a parsed score does not corrupt subsequent cached parse_score calls."""
    p = tmp_path / "cache_test.musicxml"
    p.write_text(cli.SHOWCASE_MUSICXML, encoding="utf-8")
    s1 = musescore_compat.parse_score(p)
    s1.title = "MUTATED"
    s2 = musescore_compat.parse_score(p)
    assert s2.title != "MUTATED"


def test_packaging_parity_and_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    """__all__ exports exist, py.typed ships, and --version works via CLI & python -m."""
    for name in hss.__all__:
        assert hasattr(hss, name), f"Missing __all__ export: {name}"
    pkg_dir = pathlib.Path(hss.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "__main__.py").is_file()

    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert hss.__version__ in out

    proc = subprocess.run(
        [sys.executable, "-m", "hw_score_sim", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert hss.__version__ in proc.stdout
