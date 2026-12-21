"""Unit tests for VarImpl-04:
(a) Percussion clef (clef-p-2) without G-2 fallback, 1..4-line staves, nh-x/nh-circle-x, mrep-1/mrep-2.
(b) Modern stationery bright-white >= 40% (cream/manila <= 45%), spiral/3-hole >= 18%, wire_spiral_top, no gutter overwrite.
(c) modern_tablet_stylus preset (~10% sampling, white/e-ink/dark-mode rendering, zero grain/vignette).
(d) Safe non-text graphical rehearsal marks (zero non-GT text) & structured hw_meta provenance in ml_export.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import (
    glyph_variants,
    layout_quirks,
    ml_export,
    modern_presets,
    musescore_compat,
    renderer,
    stroke_engine,
    structural_glyphs,
)


def _make_percussion_musicxml(staff_lines: int = 5, with_mrep: bool = True) -> str:
    m2_body = (
        """
      <attributes>
        <measure-style>
          <measure-repeat type="start">1</measure-repeat>
        </measure-style>
      </attributes>"""
        if with_mrep
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Drumset Test</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Drumset</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
        <staff-details><staff-lines>{staff_lines}</staff-lines></staff-details>
      </attributes>
      <note>
        <unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notehead>x</notehead>
      </note>
      <note>
        <unpitched><display-step>A</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notehead>circle-x</notehead>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
      </note>
    </measure>
    <measure number="2">{m2_body}
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>
"""


def test_percussion_clef_no_g2_fallback_and_lines_1_to_4(tmp_path: Path) -> None:
    # 1. Parsing MusicXML & MSCX percussion clefs never falls back to G-2
    for n_lines in (1, 2, 3, 4, 5):
        xml_path = tmp_path / f"perc_{n_lines}line.musicxml"
        xml_path.write_text(_make_percussion_musicxml(staff_lines=n_lines, with_mrep=True), encoding="utf-8")
        parsed = musescore_compat.parse_score(xml_path)
        assert len(parsed.parts) == 1
        part = parsed.parts[0]
        assert part.staff_lines == n_lines
        assert part.measures[0].clef == "percussion-2"
        assert part.measures[0].staff_lines == n_lines
        assert part.measures[1].measure_repeat == 1

        # Verify unpitched notes & x / circle-x noteheads parsed cleanly
        evs = [e for e in part.measures[0].events if isinstance(e, musescore_compat.NoteEvent)]
        assert len(evs) == 4
        assert evs[0].unpitched is True and evs[0].noteheads == ["x"]
        assert evs[1].unpitched is True and evs[1].noteheads == ["circle-x"]

        # End-to-end render succeeds and records exact staff_lines
        out_png = tmp_path / f"perc_{n_lines}line.png"
        gt = renderer.render_score_handwritten(
            score_path=xml_path,
            style_name=modern_presets.get_modern_preset("modern_ballpoint_black", jitter=False),
            out_png=out_png,
            seed=42 + n_lines,
            page_w=1000,
            page_h=900,
            clean_paper=True,
        )
        assert out_png.is_file()
        assert gt["systems"][0]["staves"][0]["staff_lines"] == n_lines
        assert gt["layer3_counts"]["ditto_repeats"] >= 1

    # MSCX percussion clef mapping never falls back to G-2
    assert musescore_compat._mscx_clef_code("PERC") == "percussion-2"
    assert musescore_compat._mscx_clef_code("PERC2") == "percussion-2"

    # 2. Visual check: clef-p-2 draws two vertical bars and differs distinctly from G-2
    style = modern_presets.get_modern_preset("modern_tablet_stylus", jitter=False)
    c_perc = stroke_engine.StrokeCanvas(160, 160, (1.0, 1.0, 1.0), np.random.default_rng(7))
    c_g2 = stroke_engine.StrokeCanvas(160, 160, (1.0, 1.0, 1.0), np.random.default_rng(7))
    structural_glyphs.draw_clef_variant(c_perc, 80.0, 80.0, 18.0, "clef-p-2", "classic_engraved", style, np.random.default_rng(7))
    structural_glyphs.draw_clef_variant(c_g2, 80.0, 80.0, 18.0, "G-2", "classic_engraved", style, np.random.default_rng(7))
    perc_ink = (c_perc.buf.mean(axis=2) < 0.7).sum()
    assert perc_ink > 120
    diff_px = (np.abs(c_perc.buf - c_g2.buf).mean(axis=2) > 0.15).sum()
    assert diff_px > 200

    # 3. Direct glyph checks for nh-x, nh-circle-x, mrep-1, mrep-2
    for shape in ("nh-x", "nh-circle-x"):
        c_nh = stroke_engine.StrokeCanvas(120, 120, (1.0, 1.0, 1.0), np.random.default_rng(11))
        glyph_variants.draw_notehead(c_nh, "quarter", 60.0, 60.0, 18.0, (0.1, 0.1, 0.1), style, np.random.default_rng(11), notehead_shape=shape)
        assert (c_nh.buf.mean(axis=2) < 0.7).sum() > 40

    for bars in (1, 2):
        c_mr = stroke_engine.StrokeCanvas(140, 140, (1.0, 1.0, 1.0), np.random.default_rng(13))
        glyph_variants.draw_measure_repeat(c_mr, 70.0, 70.0, 18.0, bars, (0.1, 0.1, 0.1), style, np.random.default_rng(13))
        assert (c_mr.buf.mean(axis=2) < 0.7).sum() > 60


def test_modern_stationery_bright_white_and_spiral_no_gutter_overwrite() -> None:
    n = 500
    bright_or_white = 0
    cream_or_manila = 0
    spiral_or_hole = 0
    wire_top_n = 0
    tablet_n = 0

    for i in range(n):
        st = modern_presets.sample_modern_preset(seed=20260 + i, jitter=True)
        if st.get("is_tablet_stylus", False):
            tablet_n += 1
        sub = str(st.get("substrate") or "")
        if st.get("paper_type") == "bright_white" and sub != "tablet_dark":
            bright_or_white += 1
        if st.get("paper_type") == "cream_manuscript":
            cream_or_manila += 1
        bm = str(st.get("paper_binding_mode") or "none")
        if bm in ("wire_spiral_left", "wire_spiral_top", "three_hole_punch"):
            spiral_or_hole += 1
        if bm == "wire_spiral_top":
            wire_top_n += 1

    assert bright_or_white / n >= 0.40, f"bright/off-white={bright_or_white / n:.3f} < 0.40"
    assert cream_or_manila / n <= 0.45, f"cream/manila={cream_or_manila / n:.3f} > 0.45"
    assert spiral_or_hole / n >= 0.18, f"spiral/3-hole={spiral_or_hole / n:.3f} < 0.18"
    assert wire_top_n >= 10, f"expected wire_spiral_top occurrences, got {wire_top_n}"
    assert 0.05 <= tablet_n / n <= 0.16, f"tablet sampling={tablet_n / n:.3f} outside ~10%"

    # Verify wire_spiral_top renders dark holes/wire along the top edge
    paper_top = layout_quirks.make_manuscript_paper(
        600,
        400,
        {"paper_type": "bright_white", "paper_rgb": (0.97, 0.97, 0.96), "paper_binding_mode": "wire_spiral_top"},
        np.random.default_rng(7),
    )
    top_strip = paper_top[:22, :, :].mean(axis=2)
    assert int((top_strip < 0.50).sum()) > 100


def test_modern_tablet_stylus_modes_and_clean_rendering(tmp_path: Path) -> None:
    # Distribution across pure white (#FFFFFF, 65%), e-ink (#F2F2EE, 25%), dark-mode (#121212, 10%)
    counts = {"tablet_white": 0, "eink_gray": 0, "tablet_dark": 0}
    sample_by_mode = {}
    for i in range(400):
        st = modern_presets.get_modern_preset("modern_tablet_stylus", seed=5000 + i, jitter=True)
        assert st["is_tablet_stylus"] is True
        assert st["paper_grain"] == 0.0
        assert st["paper_mottle"] == 0.0
        assert st["paper_vignette_scale"] == 0.0
        assert st["foxing_cluster_prob"] == 0.0
        assert st["optical_psf_sigma"] == 0.0
        assert st["optical_sensor_grain"] == 0.0
        sub = st["substrate"]
        counts[sub] += 1
        sample_by_mode.setdefault(sub, st)

    assert 0.55 <= counts["tablet_white"] / 400.0 <= 0.75
    assert 0.17 <= counts["eink_gray"] / 400.0 <= 0.33
    assert 0.05 <= counts["tablet_dark"] / 400.0 <= 0.16

    xml_path = tmp_path / "tab.musicxml"
    xml_path.write_text(_make_percussion_musicxml(staff_lines=5, with_mrep=False), encoding="utf-8")

    # Render pure white and dark-mode end-to-end and verify crisp contrast
    out_w = tmp_path / "tablet_white.png"
    renderer.render_score_handwritten(xml_path, sample_by_mode["tablet_white"], out_w, seed=1, page_w=900, page_h=900)
    arr_w = np.asarray(Image.open(out_w).convert("RGB"), dtype=np.float32) / 255.0
    assert float(np.percentile(arr_w, 90)) > 0.98
    assert int((arr_w.mean(axis=2) < 0.40).sum()) > 400

    out_d = tmp_path / "tablet_dark.png"
    renderer.render_score_handwritten(xml_path, sample_by_mode["tablet_dark"], out_d, seed=2, page_w=900, page_h=900)
    arr_d = np.asarray(Image.open(out_d).convert("RGB"), dtype=np.float32) / 255.0
    # Dark-mode background near #121212 (~0.07) with bright light strokes (> 0.65)
    assert float(np.percentile(arr_d, 20)) < 0.12
    assert int((arr_d.mean(axis=2) > 0.65).sum()) > 400


def test_safe_non_text_rehearsal_marks_and_hw_meta_export(tmp_path: Path) -> None:
    xml_path = tmp_path / "reh.musicxml"
    xml_path.write_text(_make_percussion_musicxml(staff_lines=5, with_mrep=True), encoding="utf-8")

    # 1. modern_rehearsal_annotated emits strictly non-text graphical rehearsal marks & hw_meta
    reh_style = modern_presets.get_modern_preset("modern_rehearsal_annotated", seed=19, jitter=True)
    assert reh_style["overlay_density"] == 0.0
    assert reh_style["rehearsal_graphics_density"] >= 0.45

    sample_reh = ml_export.render_sample(xml_path, reh_style, seed=19, page_w=1000, page_h=1200, tmp_dir=tmp_path)
    marks = sample_reh.meta.get("manuscript_marks", [])
    gfx_marks = [m for m in marks if m.get("layer") == "rehearsal_graphics"]
    assert len(gfx_marks) >= 1
    # ZERO non-GT text in rehearsal_graphics marks!
    assert all(m.get("text") is None for m in gfx_marks)
    assert not any(m.get("layer") in ("overlay_persona", "caret_callout", "chord_symbols") for m in marks)

    # 2. Structured hw_meta present on meta, canonical_row, and exported disk canonical JSON
    required_hw_meta_keys = {
        "subera",
        "preset",
        "implement",
        "substrate",
        "binding",
        "has_rehearsal_marks",
        "is_tablet_stylus",
    }
    hw_meta = sample_reh.meta["canonical_row"]["hw_meta"]
    assert required_hw_meta_keys.issubset(set(hw_meta.keys()))
    assert hw_meta["subera"] in ml_export.HW_META_SUBERAS
    assert hw_meta["preset"] == "modern_rehearsal_annotated"
    assert hw_meta["implement"] == "ink_with_rehearsal_crayon"
    assert hw_meta["has_rehearsal_marks"] is True
    assert hw_meta["is_tablet_stylus"] is False

    written = ml_export.export_dataset_sample(sample_reh, tmp_path / "out_reh", "reh0", formats=("json", "canonical"))
    canon_disk = json.loads(Path(written["canonical"]).read_text(encoding="utf-8"))
    assert "hw_meta" in canon_disk
    assert canon_disk["hw_meta"]["preset"] == "modern_rehearsal_annotated"
    assert canon_disk["hw_meta"]["has_rehearsal_marks"] is True

    # 3. Tablet preset sets is_tablet_stylus=True and subera='contemporary_1960_2026'
    tab_style = modern_presets.get_modern_preset("modern_tablet_stylus", seed=33, jitter=True)
    sample_tab = ml_export.render_sample(xml_path, tab_style, seed=33, page_w=900, page_h=900, tmp_dir=tmp_path)
    tab_hw_meta = sample_tab.meta["canonical_row"]["hw_meta"]
    assert tab_hw_meta["is_tablet_stylus"] is True
    assert tab_hw_meta["preset"] == "modern_tablet_stylus"
    assert tab_hw_meta["subera"] == "contemporary_1960_2026"
    assert tab_hw_meta["implement"] == "tablet_stylus"


def test_mixed_g2_slash_part_and_perc_3line_part_no_clef_bleed(tmp_path: Path) -> None:
    """Explicit clef-G2 part with slash/unpitched slash bar must NOT bleed into percussion-2."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Part 1</part-name></score-part>
    <score-part id="P2"><part-name>Percussion</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>5</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><slash type="start" use-stems="yes"/></measure-style>
      </attributes>
      <note>
        <unpitched><display-step>B</display-step><display-octave>4</display-octave></unpitched>
        <duration>16</duration><voice>1</voice><type>whole</type><notehead>slash</notehead>
      </note>
    </measure>
    <measure number="2">
      <attributes><measure-style><slash type="stop"/></measure-style></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
        <staff-details><staff-lines>3</staff-lines></staff-details>
      </attributes>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>16</duration><voice>1</voice><type>whole</type>
      </note>
    </measure>
    <measure number="2">
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "mixed_g2_perc3.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    parsed = musescore_compat.parse_score(xml_path)
    assert len(parsed.parts) == 2
    assert [m.clef for m in parsed.parts[0].measures] == ["G-2", "G-2"]
    assert parsed.parts[0].measures[0].key_fifths == 5
    assert [m.clef for m in parsed.parts[1].measures] == ["percussion-2", "percussion-2"]
    assert parsed.parts[1].staff_lines == 3


def test_percussion_1line_and_multistaff_vertical_centering(tmp_path: Path, monkeypatch) -> None:
    """1..5-line staves center notes by (n_staff_lines - 1), placing E4 ON 1-line, F4 above, D4 below."""
    assert [renderer._staff_center_step(n) for n in range(1, 6)] == [0, 1, 2, 3, 4]

    def _make_steps_xml(n_lines: int) -> str:
        # E4 (st_step=0), F4 (st_step=+1), D4 (st_step=-1) as whole notes
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Perc</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
        <staff-details><staff-lines>{n_lines}</staff-lines></staff-details>
      </attributes>
      <note>
        <unpitched><display-step>E</display-step><display-octave>4</display-octave></unpitched>
        <duration>16</duration><voice>1</voice><type>whole</type>
      </note>
    </measure>
    <measure number="2">
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>16</duration><voice>1</voice><type>whole</type>
      </note>
    </measure>
    <measure number="3">
      <note>
        <unpitched><display-step>D</display-step><display-octave>4</display-octave></unpitched>
        <duration>16</duration><voice>1</voice><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""

    base_style = modern_presets.get_modern_preset("modern_tablet_stylus", seed=7, jitter=False)
    clean_style = dict(base_style)
    clean_style.update(
        {
            "pitch_y_slop_sp": 0.0,
            "page_slope_deg": 0.0,
            "system_slope_deg": 0.0,
            "staff_slope_deg": 0.0,
            "staff_curve_px": 0.0,
            "staff_bspline_amp_sp": 0.0,
            "use_bspline_staff": False,
            "stroke_jitter": 0.0,
            "staff_contrast_mode": "normal",
        }
    )

    recorded_pts: list[tuple[float, float]] = []
    orig_draw_nh = glyph_variants.draw_notehead

    def _spy_draw_notehead(*args, **kwargs):
        cx_val = kwargs.get("cx") if "cx" in kwargs else args[2]
        cy_val = kwargs.get("cy") if "cy" in kwargs else args[3]
        recorded_pts.append((float(cx_val), float(cy_val)))
        return orig_draw_nh(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_notehead", _spy_draw_notehead)

    for n_lines in (1, 2, 3, 4, 5):
        recorded_pts.clear()
        xml_path = tmp_path / f"center_{n_lines}line.musicxml"
        xml_path.write_text(_make_steps_xml(n_lines), encoding="utf-8")
        out_png = tmp_path / f"center_{n_lines}line.png"
        gt = renderer.render_score_handwritten(
            score_path=xml_path,
            style_name=clean_style,
            out_png=out_png,
            seed=100 + n_lines,
            page_w=1200,
            page_h=700,
            clean_paper=True,
        )
        assert len(recorded_pts) == 3, f"expected 3 noteheads for {n_lines}-line, got {len(recorded_pts)}"
        st_gt = gt["systems"][0]["staves"][0]
        yc = float(st_gt["y_center"])
        sp = float(st_gt["sp"])
        center_step = n_lines - 1
        # st_steps are [0 (E4), +1 (F4), -1 (D4)]
        expected_offsets_sp = [-(st - center_step) * 0.5 for st in (0, 1, -1)]
        actual_offsets_sp = [(cy - yc) / sp for _, cy in recorded_pts]
        for act, exp in zip(actual_offsets_sp, expected_offsets_sp):
            assert abs(act - exp) < 0.08, (
                f"{n_lines}-line offset mismatch: actual={act:.3f} sp, expected={exp:.3f} sp"
            )

        if n_lines == 1:
            # Verify actual rendered pixels on 1-line staff: F4 centroid above yc, D4 below yc, E4 centered on yc
            arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
            ink_mask = arr.mean(axis=2) < 0.70
            centroids_sp = []
            for m_i, (cx, _) in enumerate(recorded_pts):
                x0 = max(0, int(cx - 0.8 * sp))
                x1 = min(arr.shape[1], int(cx + 0.8 * sp))
                y0 = max(0, int(yc - 1.4 * sp))
                y1 = min(arr.shape[0], int(yc + 1.4 * sp))
                band = ink_mask[y0:y1, x0:x1].copy()
                # Mask out the horizontal single staff line band (|y - yc| <= 2 px)
                yc_local = int(round(yc)) - y0
                band[max(0, yc_local - 2):min(band.shape[0], yc_local + 3), :] = False
                ys_idx, _ = np.where(band)
                assert len(ys_idx) > 20, f"expected notehead ink in measure {m_i}"
                centroids_sp.append((float(ys_idx.mean() + y0) - yc) / sp)
            # E4 centered (~0), F4 above (< -0.25 sp), D4 below (> +0.25 sp)
            assert abs(centroids_sp[0]) < 0.20, f"E4 pixel centroid off center: {centroids_sp[0]:.3f} sp"
            assert centroids_sp[1] < -0.25, f"F4 pixel centroid not above line: {centroids_sp[1]:.3f} sp"
            assert centroids_sp[2] > 0.25, f"D4 pixel centroid not below line: {centroids_sp[2]:.3f} sp"
