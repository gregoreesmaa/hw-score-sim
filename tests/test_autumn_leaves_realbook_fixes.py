"""Unit tests for Autumn Leaves (IMG_5218) Real Book simulator fixes:
1. High-superscript bare-minus minor triad mode ('E-', 'A-', etc.) and chord vocab balance.
2. Decorative 5-line blank header staff behind Real Book title ('title' in canonical OCR regions).
3. Cross-system Volta-1 bracket continuation (roof + right hook, no repeated '1.' label).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hw_score_sim import manuscript_marks, modern_presets, renderer, stroke_engine
from hw_score_sim.renderer import render_score_handwritten


def test_bare_minus_high_superscript_mode_and_chord_vocab() -> None:
    """Bare 'X-' minor triads sample ~40% high-superscript (0.68..0.85) and ~60% mid-height (0.44..0.54)."""
    # 1. Verify jazz_realbook chord vocab has healthy bare minor triad share (Em, Am).
    vocab = manuscript_marks._CHORD_VOCABS["jazz_realbook"]
    bare_minors = [c for c in vocab if len(c) in (2, 3) and c.endswith("m")]
    assert len(bare_minors) / len(vocab) >= 0.10, f"Expected >=10% bare minor triads, got {bare_minors} in {vocab}"
    assert "Em" in bare_minors and "Am" in bare_minors

    # 2. Sample bare 'E-' across deterministic seeds and inspect rendered minus bar y-height & tilt.
    st = modern_presets.get_jazz_leadsheet_preset(seed=7, jitter=False)
    st["chord_shorthand_dialect"] = "realbook_minus"
    st["chord_superscript_prob"] = 1.0
    st["chord_root_acc_superscript_prob"] = 0.0

    sp = 16.0
    y_base = 120.0
    high_count = 0
    mid_count = 0
    upward_tilts = 0
    n_trials = 120

    for seed in range(n_trials):
        canvas = stroke_engine.StrokeCanvas(width=220, height=180, bg_rgb=(1.0, 1.0, 1.0), rng=np.random.default_rng(seed))
        captured_pts: list[np.ndarray] = []
        orig_draw = stroke_engine.draw_calligraphic_polyline

        def _spy_draw(cv, pts, color, lw, style, kind="note", **kw):
            if kind == "text" and len(pts) == 3:
                arr = np.asarray(pts, dtype=np.float64)
                if (arr[:, 0].max() - arr[:, 0].min()) > sp * 0.35 and (arr[:, 1].max() - arr[:, 1].min()) < sp * 0.25:
                    captured_pts.append(arr)
            return orig_draw(cv, pts, color, lw, style, kind=kind, **kw)

        orig_mod = renderer.stroke_engine
        class _Proxy:
            def __getattr__(self, name):
                if name == "draw_calligraphic_polyline":
                    return _spy_draw
                return getattr(orig_mod, name)

        np_rng = np.random.default_rng(seed + 1000)
        sub_boxes: list[dict] = []
        renderer._draw_harmony_symbol(
            canvas, _Proxy(), "Em", 40.0, y_base, sp, (0.1, 0.1, 0.1), st, np_rng, prose_boxes=sub_boxes
        )
        assert sub_boxes, f"No prose box emitted for Em (seed={seed})"
        root_cap_h = max(sp * 1.22 * 0.68, y_base - float(sub_boxes[0]["y0"]))
        assert captured_pts, f"Expected minus bar polyline for Em (seed={seed})"
        bar_pts = captured_pts[-1]
        y_center = float(bar_pts[1, 1])
        # Account for small bow; estimate m_frac from center of the bar endpoints.
        y_mid_end = 0.5 * float(bar_pts[0, 1] + bar_pts[2, 1])
        m_frac = (y_base - y_mid_end) / root_cap_h
        if m_frac >= 0.66:
            high_count += 1
            # Slight upward left-to-right tilt => right y <= left y (within screen coords).
            if float(bar_pts[2, 1]) < float(bar_pts[0, 1]):
                upward_tilts += 1
            assert 0.66 <= m_frac <= 0.88, f"Unexpected high-sup m_frac={m_frac:.3f}"
        else:
            mid_count += 1
            assert 0.42 <= m_frac <= 0.57, f"Unexpected mid m_frac={m_frac:.3f} (y_c={y_center:.2f})"

    high_ratio = high_count / n_trials
    assert 0.25 <= high_ratio <= 0.55, f"Expected ~40% high-sup bare minus, got {high_ratio:.3f} ({high_count}/{n_trials})"
    assert mid_count > 0
    assert upward_tilts == high_count, f"Expected all high-sup minus bars to tilt slightly upward ({upward_tilts}/{high_count})"


def _autumn_title_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Autumn Leaves</work-title></work>
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>E</root-step></root><kind text="m">minor</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_realbook_decorative_title_staff_keeps_title_gt_only(tmp_path: Path) -> None:
    """Decorative 5-line blank staff renders behind Real Book title while GT emits only 'title' and unchanged staves."""
    xml_path = tmp_path / "autumn_title.musicxml"
    xml_path.write_text(_autumn_title_xml(), encoding="utf-8")

    st_off = modern_presets.get_jazz_leadsheet_preset(seed=23, jitter=False)
    st_off["page_furniture_mode"] = "jazz_realbook_chart"
    st_off["decorative_title_staff_prob"] = 0.0

    st_on = dict(st_off)
    st_on["decorative_title_staff_prob"] = 1.0

    png_off = tmp_path / "title_off.png"
    png_on = tmp_path / "title_on.png"

    gt_off = render_score_handwritten(xml_path, st_off, png_off, seed=23, page_w=1600, page_h=1100, clean_paper=True)
    gt_on = render_score_handwritten(xml_path, st_on, png_on, seed=23, page_w=1600, page_h=1100, clean_paper=True)

    # Musical system / staff counts must be identical (decorative staff is NOT a musical staff).
    assert len(gt_on["systems"]) == len(gt_off["systems"])
    assert [len(s["staves"]) for s in gt_on["systems"]] == [len(s["staves"]) for s in gt_off["systems"]]

    # Ground-truth title prose box stays strictly 'title_header' -> canonical 'title'.
    title_off = [b for b in gt_off["prose_boxes"] if b.get("class_name") == "title_header"]
    title_on = [b for b in gt_on["prose_boxes"] if b.get("class_name") == "title_header"]
    assert len(title_on) == 1 and len(title_off) == 1
    assert title_on[0]["text"].upper() == "AUTUMN LEAVES"

    canon_on = manuscript_marks.canonicalize_prose_gt_boxes(gt_on["prose_boxes"])
    canon_titles = [b for b in canon_on if b.get("class_name") == "title"]
    assert len(canon_titles) == 1 and canon_titles[0]["text"].upper() == "AUTUMN LEAVES"
    assert len(gt_on["prose_boxes"]) == len(gt_off["prose_boxes"])

    # Header band flanking the title must contain 5 horizontal staff-line dark bands only when enabled.
    from PIL import Image

    arr_off = np.asarray(Image.open(png_off).convert("L"), dtype=np.float32)
    arr_on = np.asarray(Image.open(png_on).convert("L"), dtype=np.float32)
    first_staff_top = int(float(gt_on["systems"][0]["staves"][0]["y_center"]) - 2.0 * float(gt_on["systems"][0]["staves"][0]["sp"]))
    # Probe a vertical strip left of the title text, strictly above the first musical staff.
    sys0_x0 = float(gt_on["systems"][0]["bar_x_bounds"][0][0])
    probe_x = int(max(sys0_x0 + 20.0, float(title_on[0]["x0"]) - 80.0))
    assert probe_x < int(float(title_on[0]["x0"])) - 10

    col_off = arr_off[: max(1, first_staff_top - 4), probe_x : probe_x + 40].mean(axis=1)
    col_on = arr_on[: max(1, first_staff_top - 4), probe_x : probe_x + 40].mean(axis=1)
    assert float(col_off.min()) > 245.0, "Expected blank header strip when decorative_title_staff_prob=0.0"

    dark_rows = np.where(col_on < 230.0)[0]
    assert len(dark_rows) >= 5
    # Count contiguous dark line runs (expect exactly 5 horizontal staff lines).
    runs = 1 + int(np.sum(np.diff(dark_rows) > 2))
    assert runs == 5, f"Expected 5 decorative blank staff lines in header, found {runs} (rows={dark_rows})"


def test_cross_system_volta_continuation_no_repeated_label(tmp_path: Path) -> None:
    """A multi-bar Volta-1 spanning a system break emits '1.' only once and draws roof + right hook on system 2."""
    bars = []
    for m in range(1, 9):
        attr = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        # Volta 1 spans measures 5..6 (0-indexed 4..5, crossing system break between sys0 and sys1).
        bl_l = '<barline location="left"><ending number="1" type="start">1.</ending></barline>' if m == 5 else ""
        bl_r = (
            '<barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>'
            if m == 6
            else ""
        )
        bars.append(
            f'<measure number="{m}">{attr}{bl_l}'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
            f"{bl_r}</measure>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(bars)}</part></score-partwise>'
    )
    xml_path = tmp_path / "cross_sys_volta.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    st = modern_presets.get_jazz_leadsheet_preset(seed=31, jitter=False)
    st["volta_archetype"] = "closed_box_both_hooks"
    st["volta_hook_style"] = "classic"
    st["volta_stub_prob"] = 0.0
    st["volta_open_right_prob"] = 0.0

    out_png = tmp_path / "cross_sys_volta.png"
    gt = render_score_handwritten(xml_path, st, out_png, seed=31, page_w=1050, page_h=1200, clean_paper=True)

    # Confirm the volta actually crossed a system break.
    assert len(gt["systems"]) >= 2
    sys0 = gt["systems"][0]
    sys1 = gt["systems"][1]
    assert sys0["measure_start"] <= 4 < sys0["measure_end"]
    assert sys1["measure_start"] <= 5 < sys1["measure_end"]

    # Exactly ONE volta_label box ('1.') on the opening measure (measure_idx=4, sys_idx=0).
    v_labels = [b for b in gt["prose_boxes"] if b.get("class_name") == "volta_label"]
    assert len(v_labels) == 1, f"Expected single volta_label across system break, got {v_labels}"
    assert v_labels[0]["text"] == "1."
    assert int(v_labels[0]["sys_idx"]) == 0
    assert int(v_labels[0]["measure_idx"]) == 4

    # System 2 continuation bar (measure 5) must still have a horizontal volta roof stroke above its staff
    # and a right-hand downward hook near its closing barline.
    from PIL import Image

    arr = np.asarray(Image.open(out_png).convert("L"), dtype=np.float32)
    sp1 = float(sys1["staves"][0]["sp"])
    top1 = int(float(sys1["staves"][0]["y_center"]) - 2.0 * sp1)
    bx0, bx1 = sys1["bar_x_bounds"][0]
    mid_x = int(0.5 * (float(bx0) + float(bx1)))
    y0 = max(0, top1 - int(4.5 * sp1))
    y1 = max(y0 + 1, top1 - int(1.0 * sp1))
    assert float(arr[y0:y1, mid_x - 3 : mid_x + 4].min()) < 160.0, "Expected continuation volta roof stroke on system 2"
    # Verify right-hand downward hook near bx1
    hook_x = int(round(float(bx1) - sp1 * 0.15))
    roof_rows = np.where(arr[y0:y1, mid_x] < 160.0)[0]
    assert len(roof_rows) > 0
    roof_y = y0 + int(roof_rows[0])
    hk_y0 = roof_y + int(round(sp1 * 0.35))
    hk_y1 = roof_y + int(round(sp1 * 0.95))
    assert float(arr[hk_y0:hk_y1, max(0, hook_x - 4) : hook_x + 5].min()) < 160.0, "Expected right-hand downward volta hook on system 2"
