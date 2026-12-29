"""CPU unit tests for Iter46-W2-9:
1. Bidirectional dark-staff / faint-pencil contrast mode (`dark_staff_faint_pencil`
   and configurable `staff_ink_alpha` vs `note_ink_alpha`).
2. `19c_sepia_quartet` historical manuscript preset (warm iron-gall sepia ink,
   aged cotton rag paper tint, 19th-century calligraphic stroke weight, subtle
   bleed-through, supporting 4-staff string quartet scores at sp >= 9-12 px).
3. Backward compatibility & deterministic seeding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import (
    HAIRLINE_INK_MODES,
    ScribeSampler,
    apply_hairline_ink_profile,
    cli,
    get_19c_sepia_quartet_preset,
    get_archival_v08_preset,
    get_style,
    list_styles,
    render_sample,
    render_score_handwritten,
    resolve_page_and_expressive_profile,
)
from hw_score_sim.glyph_variants import draw_notehead
from hw_score_sim.stroke_engine import StrokeCanvas, draw_staff_line
from hw_score_sim.styles import interpolate_styles, validate_style

_QUARTET_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>String Quartet in D minor</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Violin I</part-name></score-part>
    <score-part id="P2"><part-name>Violin II</part-name></score-part>
    <score-part id="P3"><part-name>Viola</part-name></score-part>
    <score-part id="P4"><part-name>Violoncello</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>C</step><alter>1</alter><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>C</sign><line>3</line></clef>
      </attributes>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
  </part>
  <part id="P4">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration><type>half</type></note>
      <note><pitch><step>A</step><octave>2</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration><type>half</type></note>
      <note><pitch><step>D</step><octave>2</octave></pitch><duration>8</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""

_MINI_SOLO_XML = """<?xml version="1.0" encoding="UTF-8"?>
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
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def test_dark_staff_faint_pencil_darker_staff_than_notehead_pixels() -> None:
    """Measure actual rendered staff-line luminance vs notehead luminance."""
    base = get_style("baroque_quill_neat")
    st = apply_hairline_ink_profile(base, mode="dark_staff_faint_pencil", clean_paper=True)
    assert "dark_staff_faint_pencil" in HAIRLINE_INK_MODES
    assert float(st["staff_ink_alpha"]) > float(st["note_ink_alpha"])

    paper = tuple(st.get("paper_rgb", (0.94, 0.92, 0.89)))
    sp = 14.0

    # Render isolated staff line and isolated filled notehead onto identical clean canvases
    c_staff = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(77))
    draw_staff_line(c_staff, 10.0, 150.0, lambda x: 40.0 + 0.0 * x, st["staff_ink_rgb"], 1.8, st)
    lum_staff = _luminance(c_staff.buf)
    staff_ink_mask = lum_staff < (_luminance(np.full((1, 1, 3), paper, dtype=np.float32))[0, 0] - 0.05)
    assert np.count_nonzero(staff_ink_mask) > 80
    mean_staff_lum = float(np.mean(lum_staff[staff_ink_mask]))

    c_note = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(77))
    draw_notehead(c_note, "quarter", 80.0, 40.0, sp, st["ink_rgb"], st, np.random.default_rng(78))
    lum_note = _luminance(c_note.buf)
    note_ink_mask = lum_note < (_luminance(np.full((1, 1, 3), paper, dtype=np.float32))[0, 0] - 0.03)
    assert np.count_nonzero(note_ink_mask) > 40
    mean_note_lum = float(np.mean(lum_note[note_ink_mask]))

    assert mean_staff_lum < mean_note_lum - 0.08, (
        f"Expected dark staff luminance ({mean_staff_lum:.4f}) < faint pencil notehead luminance ({mean_note_lum:.4f})"
    )


def test_configurable_staff_vs_note_ink_alpha_bidirectional(tmp_path: Path) -> None:
    """Configurable staff_ink_alpha vs note_ink_alpha drives bidirectional contrast."""
    base = get_style("modern_jazz_lead_sheet")
    paper = (0.96, 0.95, 0.92)
    ink_col = (0.16, 0.16, 0.18)

    # Case A: dark crisp staff (alpha=0.96), faint pencil notehead (alpha=0.28)
    st_dark_staff = dict(base, staff_ink_alpha=0.96, note_ink_alpha=0.28, ink_var=0.0)
    validate_style(st_dark_staff)

    cs_a = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_staff_line(cs_a, 15.0, 145.0, lambda x: 40.0 + 0.0 * x, ink_col, 2.0, st_dark_staff)
    cn_a = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_notehead(cn_a, "quarter", 80.0, 40.0, 14.0, ink_col, st_dark_staff, np.random.default_rng(12))

    staff_lum_a = float(np.min(_luminance(cs_a.buf)))
    note_lum_a = float(np.min(_luminance(cn_a.buf)))
    assert staff_lum_a < note_lum_a - 0.15

    # Case B: faint staff (alpha=0.28), dark crisp notehead (alpha=0.96)
    st_faint_staff = dict(base, staff_ink_alpha=0.28, note_ink_alpha=0.96, ink_var=0.0)
    cs_b = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_staff_line(cs_b, 15.0, 145.0, lambda x: 40.0 + 0.0 * x, ink_col, 2.0, st_faint_staff)
    cn_b = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_notehead(cn_b, "quarter", 80.0, 40.0, 14.0, ink_col, st_faint_staff, np.random.default_rng(12))

    staff_lum_b = float(np.min(_luminance(cs_b.buf)))
    note_lum_b = float(np.min(_luminance(cn_b.buf)))
    assert staff_lum_b > note_lum_b + 0.15

    # Verify full render_score_handwritten accepts staff_ink_alpha / note_ink_alpha kwargs & ScribeSampler
    xml_path = tmp_path / "solo.musicxml"
    xml_path.write_text(_MINI_SOLO_XML, encoding="utf-8")
    out_png = tmp_path / "alpha_override.png"
    gt = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        out_png,
        seed=46,
        page_w=900,
        page_h=1100,
        staff_ink_alpha=0.95,
        note_ink_alpha=0.32,
    )
    assert gt["style_metadata"]["staff_ink_alpha"] == 0.95
    assert gt["style_metadata"]["note_ink_alpha"] == 0.32

    sampler_ds = ScribeSampler(master_seed=46, ink_contrast_mode="dark_staff_faint_pencil")
    sampled_st, sampled_seed = sampler_ds.sample("test_piece", variant_idx=0)
    assert sampled_st["hairline_ink_mode"] == "dark_staff_faint_pencil"
    assert float(sampled_st["staff_ink_alpha"]) > float(sampled_st["note_ink_alpha"])
    assert (sampled_st, sampled_seed) == sampler_ds.sample("test_piece", variant_idx=0)


def test_19c_sepia_quartet_preset_properties_and_backward_compat() -> None:
    """Verify 19c_sepia_quartet accessors, warm sepia R>G>B, bleed, and 234-style compatibility."""
    assert len(list_styles()) == 239

    p1 = get_19c_sepia_quartet_preset()
    p2 = get_style("19c_sepia_quartet")
    p3 = get_archival_v08_preset("19c_sepia_quartet")
    assert p1 == p2 == p3
    validate_style(p1)

    assert p1["name"] == "19c_sepia_quartet"
    assert p1["era"] == "romantic"
    assert p1["subera"] == "historical_19c"
    assert p1["paper_type"] == "aged_rag"
    assert 0.05 <= float(p1["bleed_through"]) <= 0.25
    assert 0.05 <= float(p1["verso_bleed_alpha"]) <= 0.20

    # Warm iron-gall sepia ink, staff ink, and aged cotton paper all satisfy R > G > B
    for key in ("ink_rgb", "staff_ink_rgb", "paper_rgb"):
        r, g, b = p1[key]
        assert r > g > b, f"Expected warm sepia R > G > B for {key}, got {p1[key]}"

    # Profile resolver must preserve the warm sepia palette (not clobber ink_rgb/paper_rgb/staff_ink_rgb)
    # AND must route 19c_sepia_quartet through the Historical 18c-19c realism physics block.
    resolved = resolve_page_and_expressive_profile(p1)
    assert float(resolved["calligraphic_taper_strength"]) >= 0.58
    assert float(resolved["archival_micro_grain"]) >= 0.058
    assert float(resolved["ledger_jitter_strength"]) >= 0.55
    assert float(resolved["archival_clef_calligraphy"]) >= 0.65
    assert float(resolved["archival_ink_contrast_stretch"]) >= 0.22
    assert resolved.get("modern_paper_micro_grain") is None
    eff_ink = resolved.get("ink_rgb", p1["ink_rgb"])
    assert eff_ink == p1["ink_rgb"]
    assert eff_ink[0] > eff_ink[1] > eff_ink[2]
    eff_staff_ink = resolved.get("staff_ink_rgb", p1["staff_ink_rgb"])
    assert eff_staff_ink == p1["staff_ink_rgb"]
    assert eff_staff_ink[0] > eff_staff_ink[1] > eff_staff_ink[2]
    eff_paper = resolved.get("paper_rgb", p1["paper_rgb"])
    assert eff_paper[0] > eff_paper[1] > eff_paper[2]


def test_note_ink_alpha_without_staff_ink_alpha_does_not_fade_staff(tmp_path: Path) -> None:
    """Setting note_ink_alpha=0.28 without staff_ink_alpha must not fade staff lines."""
    xml_path = tmp_path / "solo_alpha.musicxml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )

    out_base = tmp_path / "base.png"
    out_faint_notes = tmp_path / "faint_notes.png"

    gt_base = render_score_handwritten(
        xml_path,
        "modern_jazz_lead_sheet",
        out_base,
        seed=101,
        page_w=900,
        page_h=700,
        clean_paper=True,
    )
    gt_faint = render_score_handwritten(
        xml_path,
        "modern_jazz_lead_sheet",
        out_faint_notes,
        seed=101,
        page_w=900,
        page_h=700,
        clean_paper=True,
        note_ink_alpha=0.28,
    )
    assert gt_faint["style_metadata"]["note_ink_alpha"] == 0.28
    assert gt_faint["style_metadata"].get("staff_ink_alpha") is None

    arr_base = _luminance(np.asarray(Image.open(out_base).convert("RGB"), dtype=np.float32) / 255.0)
    arr_faint = _luminance(np.asarray(Image.open(out_faint_notes).convert("RGB"), dtype=np.float32) / 255.0)

    # Sample the clean unobstructed interior staff span (x in [500, 680]) before the final barline
    st_gt = next(s for s in gt_base["systems"] if not s.get("is_blank_prerule"))["staves"][0]
    y_top = max(0, int(st_gt["y_center"] - 2.0 * st_gt["sp"]) - 4)
    y_bot = min(arr_base.shape[0], int(st_gt["y_center"] + 2.0 * st_gt["sp"]) + 4)
    staff_tail_base = arr_base[y_top:y_bot, 500:680]
    staff_tail_faint = arr_faint[y_top:y_bot, 500:680]
    base_min_lum = float(np.percentile(staff_tail_base, 2))
    faint_min_lum = float(np.percentile(staff_tail_faint, 2))
    assert abs(faint_min_lum - base_min_lum) < 0.05, (
        f"Staff lines faded when only note_ink_alpha=0.28 was set: base={base_min_lum:.4f}, faint={faint_min_lum:.4f}"
    )

    # Also verify apply_hairline_ink_profile preserves _orig_staff_opacity for draw_staff_line
    base_st = dict(get_style("baroque_quill_neat"), note_ink_alpha=0.28)
    hl_st = apply_hairline_ink_profile(base_st, mode="pencil_hairline", clean_paper=True)
    assert hl_st.get("staff_ink_alpha") is None
    assert hl_st.get("_orig_staff_opacity", 0.0) >= 0.70

    paper = (0.95, 0.94, 0.91)
    ink_col = (0.16, 0.16, 0.18)
    c_staff = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_staff_line(c_staff, 15.0, 145.0, lambda x: 40.0 + 0.0 * x, ink_col, 2.0, hl_st)
    c_note = StrokeCanvas(160, 80, paper, rng=np.random.default_rng(11))
    draw_notehead(c_note, "quarter", 80.0, 40.0, 14.0, ink_col, hl_st, np.random.default_rng(12))
    assert float(np.min(_luminance(c_staff.buf))) < float(np.min(_luminance(c_note.buf))) - 0.15


def test_interpolate_styles_handles_none_ink_alpha_keys() -> None:
    """interpolate_styles must not raise TypeError when staff_ink_alpha/note_ink_alpha are None."""
    sa = dict(get_style("baroque_quill_neat"), staff_ink_alpha=None, note_ink_alpha=None)
    sb = dict(get_style("modern_jazz_lead_sheet"), staff_ink_alpha=0.50, note_ink_alpha=None)
    blended_ab = interpolate_styles(sa, sb, 0.5)
    assert abs(float(blended_ab["staff_ink_alpha"]) - 0.70) < 1e-6
    assert blended_ab.get("note_ink_alpha") is None

    sc = dict(get_style("modern_jazz_lead_sheet"), staff_ink_alpha=None, note_ink_alpha=0.30)
    blended_ac = interpolate_styles(sa, sc, 0.5)
    assert blended_ac.get("staff_ink_alpha") is None
    assert abs(float(blended_ac["note_ink_alpha"]) - 0.61) < 1e-6


def test_19c_sepia_quartet_renders_4staff_quartet_deterministically(tmp_path: Path) -> None:
    """Render 4-staff string quartet with 19c_sepia_quartet at sp >= 9-12 px, warm sepia R>G>B."""
    xml_path = tmp_path / "quartet.musicxml"
    xml_path.write_text(_QUARTET_MUSICXML, encoding="utf-8")

    out1 = tmp_path / "q1.png"
    out2 = tmp_path / "q2.png"

    gt1 = render_score_handwritten(
        xml_path,
        "19c_sepia_quartet",
        out1,
        seed=1901,
        page_w=1400,
        page_h=1050,
    )
    gt2 = render_score_handwritten(
        xml_path,
        "19c_sepia_quartet",
        out2,
        seed=1901,
        page_w=1400,
        page_h=1050,
    )

    assert out1.exists() and out1.stat().st_size > 0
    assert out1.read_bytes() == out2.read_bytes()
    assert gt1["systems"] == gt2["systems"]
    assert gt1["style"] == "19c_sepia_quartet"
    assert gt1["has_verso_bleed"] if "has_verso_bleed" in gt1 else gt1["verso_bleed_alpha"] > 0.0

    active_systems = [s for s in gt1["systems"] if not s.get("is_blank_prerule")]
    assert len(active_systems) >= 1
    for sys_gt in active_systems:
        assert len(sys_gt["staves"]) == 4
        for st_gt in sys_gt["staves"]:
            assert float(st_gt["sp"]) >= 9.0, f"Expected sp >= 9 px for 4-staff quartet, got {st_gt['sp']}"

    # Portrait 1650x2200 check as well (sp >= 12 px)
    out_port = tmp_path / "q_port.png"
    gt_port = render_score_handwritten(
        xml_path,
        "19c_sepia_quartet",
        out_port,
        seed=1901,
        page_w=1650,
        page_h=2200,
    )
    port_active = [s for s in gt_port["systems"] if not s.get("is_blank_prerule")]
    assert len(port_active) >= 1
    assert all(float(st["sp"]) >= 12.0 for st in port_active[0]["staves"])

    # Rendered pixels must exhibit warm sepia tint (R > G > B) on paper and ink
    arr = np.asarray(Image.open(out1).convert("RGB"), dtype=np.float32)
    mean_rgb = arr.mean(axis=(0, 1))
    assert mean_rgb[0] > mean_rgb[1] > mean_rgb[2], f"Expected warm sepia R > G > B page tint, got {mean_rgb}"

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    dark_pixels = arr[lum < np.percentile(lum, 3)]
    dark_mean = dark_pixels.mean(axis=0)
    assert dark_mean[0] > dark_mean[1] > dark_mean[2], f"Expected warm sepia R > G > B ink tint, got {dark_mean}"

    # Verify render_sample and CLI compatibility
    sample = render_sample(xml_path, "19c_sepia_quartet", seed=1901, page_w=1400, page_h=1050)
    assert sample.image.size == (1400, 1050)
    rc = cli.main(
        [
            "--input",
            str(xml_path),
            "--styles",
            "19c_sepia_quartet",
            "--era",
            "historical",
            "--out-dir",
            str(tmp_path / "cli_out"),
            "--seed",
            "1901",
        ]
    )
    assert rc == 0


def test_r1_fixes_opacity_override_rastrum_sampler_and_historical_clean() -> None:
    """Regression checks for Round-1 hw-score-sim fixes."""
    from hw_score_sim.profile_resolver import sanitize_historical_clean_style
    from hw_score_sim.stroke_engine import _perturb_ink_color
    from hw_score_sim.structural_glyphs import _keysig_params
    from hw_score_sim.styles import sample_random_scribe

    # 1. hairline_needle_acc and opacity_override must not be clobbered by note_ink_alpha
    base = dict(get_style("baroque_quill_neat"), note_ink_alpha=0.95, stroke_opacity=0.95, ink_var=0.0)
    local, _ = _keysig_params("hairline_needle_acc", base)
    assert local.get("note_ink_alpha") is None
    assert float(local["opacity_override"]) <= 0.78
    _, eff_op = _perturb_ink_color((0.1, 0.1, 0.1), local, np.random.default_rng(1))
    assert eff_op <= 0.78 + 1e-6

    # 2. rastrum_coherent and rastrum_coherent_quill resolve identically in profile_resolver,
    #    and sample_random_scribe emits rastrum_coherent_quill
    s_a = dict(get_style("baroque_quill_neat"), staff_ruling_mode="rastrum_coherent")
    s_b = dict(get_style("baroque_quill_neat"), staff_ruling_mode="rastrum_coherent_quill")
    for k in ("staff_lr_fade", "staff_line_weight_profile", "staff_end_stagger_sp", "staff_dry_skip_prob"):
        s_a.pop(k, None)
        s_b.pop(k, None)
    r_a = resolve_page_and_expressive_profile(s_a)
    r_b = resolve_page_and_expressive_profile(s_b)
    for k in ("staff_lr_fade", "staff_line_weight_profile", "staff_end_stagger_sp", "staff_dry_skip_prob"):
        assert r_a[k] == r_b[k]
    for seed_i in range(10):
        sampled = sample_random_scribe(np.random.default_rng(seed_i))
        assert sampled["staff_ruling_mode"] != "rastrum_coherent"

    # 3. Modern ScribeSampler path runs shared verso_bleed & v65 style hooks
    mod_sampler = ScribeSampler(master_seed=99, era="20c_21c", verso_bleed=0.11)
    st_mod, _ = mod_sampler.sample("mod_piece", variant_idx=0)
    assert st_mod["verso_bleed_alpha"] == 0.11
    assert st_mod["margin_annotations_prob"] == 0.0
    assert "wavy_tacet_prob" in st_mod
    assert "winged_repeat_prob" in st_mod

    # 4. sanitize_historical_clean_style respects stroke_opacity=0.80 instead of forcing 0.92
    hc = sanitize_historical_clean_style(dict(get_style("baroque_quill_neat"), stroke_opacity=0.80))
    assert abs(float(hc["stroke_opacity"]) - 0.80) < 1e-6


def test_r2_fixes_tool_rest_palette_and_sampler() -> None:
    """Regression checks for Round-2 hw-score-sim fixes."""
    from hw_score_sim.manuscript_marks import _tool_style
    from hw_score_sim.real_hw_calibration import sample_calibrated_style_overrides
    from hw_score_sim.rest_variants import _local_style

    # 1. _tool_style sets opacity_override and clears note_ink_alpha so highlighters stay translucent
    base = dict(get_style("baroque_quill_neat"), note_ink_alpha=0.95, opacity_override=0.95)
    tool_st, _ = _tool_style(base, "highlighter_yellow")
    assert "note_ink_alpha" not in tool_st
    assert abs(float(tool_st["opacity_override"]) - 0.26) < 1e-6

    # 2. _local_style sets opacity_override and clears note_ink_alpha when stroke_opacity is overridden
    rest_st = _local_style(base, stroke_opacity=0.61)
    assert "note_ink_alpha" not in rest_st
    assert abs(float(rest_st["opacity_override"]) - 0.61) < 1e-6

    # 3. preserve_preset_palette skips paper_rgb and ink_rgb calibrated overrides
    sepia = get_19c_sepia_quartet_preset()
    preset = {
        "knobs": {"wobble_px": {"mean": 0.4, "std": 0.05, "min": 0.1, "max": 1.0}},
        "color_stats": {
            "paper_rgb": {"mean": [0.98, 0.98, 0.98], "std": [0.01, 0.01, 0.01]},
            "ink_rgb": {"mean": [0.05, 0.05, 0.05], "std": [0.01, 0.01, 0.01]},
        },
    }
    for s_i in range(20):
        ov, _ = sample_calibrated_style_overrides(sepia, preset, seed=s_i, raw_anchor_prob=0.25)
        assert "paper_rgb" not in ov
        assert "ink_rgb" not in ov

    # 4. ScribeSampler respects explicit style_pool even with era='modern', and recognizes modern_classic
    pool_sampler = ScribeSampler(master_seed=17, era="modern", style_pool=("fountain_pen_calligraphy",), scanner_border_prob=1.0)
    assert pool_sampler.modern_era_ratio == 0.0
    sampled, _ = pool_sampler.sample("modern_calligraphy", variant_idx=0)
    assert sampled["era"] == "modern_classic"
    assert sampled.get("scanner_border_mode") is None


def test_r3_renderer_preserves_profile_resolver_calibrations(tmp_path: Path) -> None:
    """Round-3 F2#1: renderer must not clobber resolve_page_and_expressive_profile calibrations with raw_style."""
    raw = dict(get_style("baroque_quill_neat"))
    resolved = resolve_page_and_expressive_profile(raw)
    assert float(resolved["stroke_scale"]) > float(raw["stroke_scale"]) + 0.1

    xml_path = tmp_path / "r3_solo.musicxml"
    xml_path.write_text(_MINI_SOLO_XML, encoding="utf-8")
    gt = render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        tmp_path / "r3_out.png",
        seed=46,
        page_w=900,
        page_h=700,
    )
    assert abs(float(gt["style_metadata"]["stroke_scale"]) - float(resolved["stroke_scale"])) < 1e-3
