"""Unit & end-to-end tests for v0.10.16 VARIANCE.md v3 compliance and bugfixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hw_score_sim import (
    CANONICAL_ROW_FIELDS,
    FiguredBassEvent,
    HarmonyEvent,
    L3_SCRIPT_STYLES,
    MODERN_PAD_GRIDS,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    RehearsalEvent,
    ScribeSampler,
    __version__,
    export_dataset_sample,
    export_score_to_musicxml,
    infer_instrumentation_tier,
    modern_presets,
    normalize_canonical_era,
    parse_score,
    profile_resolver,
    render_sample,
    render_score_handwritten,
    to_canonical_row,
)
from hw_score_sim.renderer import SystemLayout, _draw_page_furniture
from hw_score_sim.stroke_engine import StrokeCanvas

_L3_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Layer 3 Full Test</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Lead</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><rehearsal enclosure="rectangle">A</rehearsal></direction-type>
      </direction>
      <harmony placement="above">
        <root><root-step>G</root-step></root>
        <kind>dominant</kind>
        <bass><bass-step>B</bass-step></bass>
      </harmony>
      <figured-bass placement="below">
        <figure><figure-number>6</figure-number></figure>
        <figure><prefix>sharp</prefix><figure-number>4</figure-number><extend/></figure>
      </figured-bass>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
      <harmony placement="above">
        <root><root-step>C</root-step></root>
        <kind text="maj7">major-seventh</kind>
      </harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <measure-style><measure-repeat type="start">1</measure-repeat></measure-style>
      </attributes>
      <direction placement="above">
        <direction-type><rehearsal enclosure="circle">2</rehearsal></direction-type>
      </direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="5">
      <note><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="6">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
    <measure number="7">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""

_PLAIN_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Lead</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_version_is_0_10_16() -> None:
    assert tuple(int(x) for x in __version__.split(".")) >= (0, 10, 16)


def test_p0_zero_decorative_overlays_by_default(tmp_path: Path) -> None:
    # 1. All 5 modern presets (raw and jittered) default to 0.0 decorative overlays
    for name in modern_presets.MODERN_PRESET_NAMES:
        raw = modern_presets.get_modern_preset(name, jitter=False)
        jit = modern_presets.get_modern_preset(name, seed=101, jitter=True)
        for st in (raw, jit):
            assert st["overlay_density"] == 0.0, name
            assert st["margin_annotations_prob"] == 0.0, name
            assert st["chord_symbols_prob"] == 0.0, name
            assert st["whiteout_pasteover_prob"] <= 0.05, name
        # Single-roll check (not 0.04 * 0.04); digital tablet preset has 0.0 whiteout
        if name == "modern_tablet_stylus":
            assert jit["whiteout_pasteover_prob"] == 0.0
        else:
            assert jit["whiteout_pasteover_prob"] == pytest.approx(0.04)

    # 2. Historical-clean & scan-ink & default profile resolver zero decorative text overlays
    hc = profile_resolver.sanitize_historical_clean_style({"name": "hc_test", "era": "classical"})
    assert hc["overlay_density"] == 0.0
    assert hc["margin_annotations_prob"] == 0.0
    assert hc["caret_callout_prob"] == 0.0

    from hw_score_sim import get_style

    res = profile_resolver.resolve_page_and_expressive_profile(get_style("beethoven_hurried_autograph"))
    assert res["overlay_density"] == 0.0
    assert res["chord_symbols_prob"] == 0.0
    assert res["caret_callout_prob"] == 0.0

    # 3. ml_export.render_sample strips decorative overlays by default even if passed in scribe dict
    noisy_style = modern_presets.get_modern_preset("modern_rehearsal_annotated", jitter=False)
    noisy_style["overlay_density"] = 0.95
    noisy_style["margin_annotations_prob"] = 1.0
    noisy_style["caret_callout_prob"] = 1.0
    sample_clean = render_sample(_PLAIN_MUSICXML, noisy_style, seed=7, page_w=900, page_h=1100, tmp_dir=tmp_path)
    marks = sample_clean.meta.get("manuscript_marks", [])
    assert not any(m.get("layer") in ("overlay_persona", "caret_callout", "chord_symbols") for m in marks)

    # 4. Explicit caller override still works outside ML default
    sample_opt_in = render_sample(
        _PLAIN_MUSICXML,
        noisy_style,
        seed=7,
        page_w=900,
        page_h=1100,
        allow_decorative_overlays=True,
        tmp_dir=tmp_path,
    )
    assert sample_opt_in.image.size == (900, 1100)


def test_p0_modern_era_ratio_and_extreme_stress_clamp() -> None:
    sampler = ScribeSampler(preset="wild_archive", master_seed=2026)
    assert sampler.modern_era_ratio == pytest.approx(0.55)

    n = 400
    modern_cnt = 0
    for i in range(n):
        st, _ = sampler.sample(f"piece_{i}", variant_idx=0)
        if normalize_canonical_era(st.get("era"), st) == "20c_21c":
            modern_cnt += 1
    ratio = modern_cnt / float(n)
    assert 0.50 <= ratio <= 0.65, f"Expected modern ratio in [0.50, 0.65], got {ratio:.3f}"

    # Explicit overrides
    hist_sampler = ScribeSampler(preset="wild_archive", master_seed=2026, era="historical")
    assert hist_sampler.modern_era_ratio == 0.0
    mod_sampler = ScribeSampler(preset="wild_archive", master_seed=2026, era="20c_21c")
    assert mod_sampler.modern_era_ratio == 1.0
    st_m, _ = mod_sampler.sample("only_modern", variant_idx=0)
    assert normalize_canonical_era(st_m.get("era"), st_m) == "20c_21c"

    # extreme_stress clamp must NOT force margin_annotations_prob > 0 on modern presets
    stress_sampler = ScribeSampler(preset="extreme_stress", master_seed=42, era="20c_21c")
    st_s, _ = stress_sampler.sample("stress_mod", variant_idx=0)
    assert st_s["margin_annotations_prob"] == 0.0


def test_p0_14_field_canonical_row_schema_and_max_parts_parity(tmp_path: Path) -> None:
    sample = render_sample(
        _L3_MUSICXML,
        modern_presets.get_modern_preset("modern_pencil_hb", jitter=False),
        seed=11,
        page_w=1200,
        page_h=900,
        tmp_dir=tmp_path,
    )
    row = sample.meta["canonical_row"]
    assert tuple(row.keys()) == CANONICAL_ROW_FIELDS
    assert len(row) == len(CANONICAL_ROW_FIELDS)
    assert isinstance(row["hw_meta"], dict)
    assert row["domain"] == "hw_sim"
    assert row["license"] == "CC0-1.0"
    assert row["generator"] == f"hw-score-sim@{__version__}"
    assert row["era"] == "20c_21c"
    assert row["orientation"] == "landscape"
    assert row["tier"] == "T1_solo"
    assert row["capture"] == "clean"
    assert row["layer_mask"] == 15
    assert isinstance(row["xml_ref"], dict) and len(row["xml_ref"]["sha256"]) == 64

    written = export_dataset_sample(sample, tmp_path / "exp", "item0", formats=("json", "canonical"))
    canon_disk = json.loads(Path(written["canonical"]).read_text(encoding="utf-8"))
    assert tuple(canon_disk.keys()) == CANONICAL_ROW_FIELDS
    assert canon_disk["image"].endswith("item0.png")

    # Tier mapping sanity
    assert infer_instrumentation_tier(1) == "T1_solo"
    assert infer_instrumentation_tier(2) == "T3_keyboard"
    assert infer_instrumentation_tier(4) == "T4_quartet_satb"
    assert infer_instrumentation_tier(3) == "T5_ensemble"
    assert infer_instrumentation_tier(6) == "T5_ensemble"
    assert infer_instrumentation_tier(16) == "T6_large_band_orch"

    # max_parts parity between visual render and exported MusicXML
    parts = [
        PartData(
            name=f"P{i}",
            staff_index=i,
            measures=[MeasureData(number=1, events=[NoteEvent([4], [None], "whole")])],
        )
        for i in range(6)
    ]
    multi = ParsedScore(title="SixPart", source_path="<mem>", parts=parts)
    s_mp = render_sample(multi, "baroque_quill_neat", seed=5, page_w=900, page_h=1200, max_parts=3, tmp_dir=tmp_path)
    active_sys = [s for s in s_mp.meta["systems"] if not s["is_blank_prerule"]]
    assert len(active_sys[0]["staves"]) == 3
    reparsed = parse_score(tmp_path / "sys0.musicxml") if False else None
    sys0_xml = tmp_path / "sys0_mp.musicxml"
    sys0_xml.write_text(s_mp.musicxml_systems[0], encoding="utf-8")
    reparsed = parse_score(sys0_xml)
    assert len(reparsed.parts) == 3


def test_p1_layer3_harm_reh_fb_parse_export_and_render(tmp_path: Path) -> None:
    xml_path = tmp_path / "l3.musicxml"
    xml_path.write_text(_L3_MUSICXML, encoding="utf-8")
    parsed = parse_score(xml_path)
    m1 = parsed.parts[0].measures[0]
    m2 = parsed.parts[0].measures[1]
    assert [h.text for h in m1.harmonies] == ["G7/B", "Cmaj7"]
    assert [(r.text, r.enclosure) for r in m1.rehearsals] == [("A", "rectangle")]
    assert [(r.text, r.enclosure) for r in m2.rehearsals] == [("2", "circle")]
    assert len(m1.figured_bass) == 1
    assert m1.figured_bass[0].figures == ["6", "#4"]
    assert m1.figured_bass[0].extend is True
    assert m2.measure_repeat == 1

    # Round-trip export
    rt_path = tmp_path / "rt.musicxml"
    export_score_to_musicxml(parsed, rt_path)
    reparsed = parse_score(rt_path)
    rm1 = reparsed.parts[0].measures[0]
    assert [h.text for h in rm1.harmonies] == ["G7/B", "Cmaj7"]
    assert rm1.rehearsals[0].text == "A"
    assert rm1.figured_bass[0].figures == ["6", "#4"]

    # End-to-end visual render
    out_png = tmp_path / "l3_render.png"
    gt = render_score_handwritten(
        xml_path,
        modern_presets.get_modern_preset("modern_fineliner_jazz", jitter=False),
        out_png,
        seed=17,
        page_w=1200,
        page_h=1500,
        clean_paper=True,
    )
    assert gt["layer3_counts"]["harmonies"] >= 2
    assert gt["layer3_counts"]["rehearsals"] >= 2
    assert gt["layer3_counts"]["figured_bass"] >= 1
    assert gt["layer3_counts"]["ditto_repeats"] >= 1
    assert gt["l3_script_style"] == "all_caps_copyist"


def test_p1_substrates_allographs_corrosion_script_modes_and_guards(tmp_path: Path) -> None:
    # 1. >=15% 20c-21c pad substrates in jittered modern presets
    pad_hits = 0
    for i in range(120):
        st = modern_presets.sample_modern_preset(seed=500 + i, jitter=True)
        if st.get("paper_background_grid") in MODERN_PAD_GRIDS:
            pad_hits += 1
    assert pad_hits / 120.0 >= 0.12  # 20% target with finite-sample margin

    # 2. Historical/sepia/hairline profiles NEVER emit three_hole_punch
    base_punch = {"name": "hist_punch", "era": "classical", "paper_binding_mode": "three_hole_punch"}
    sep = profile_resolver.apply_sepia_archival_profile(base_punch, mode="aged")
    assert sep["paper_binding_mode"] == "none"
    assert sep["iron_gall_corrosion_prob"] <= 0.10
    assert sep["l3_script_style"] == "cursive_kurrent"

    hl = profile_resolver.apply_hairline_ink_profile(base_punch, mode="faint_sepia")
    assert hl["paper_binding_mode"] == "none"
    assert hl["iron_gall_corrosion_prob"] <= 0.10

    # 3. Custodes, colla parte, iron-gall corrosion & cursive_kurrent render cleanly
    xml_path = tmp_path / "custos.musicxml"
    xml_path.write_text(_L3_MUSICXML, encoding="utf-8")
    st_arch = profile_resolver.apply_sepia_archival_profile({"name": "baroque_test", "era": "baroque"}, mode="aged")
    st_arch["custodes_prob"] = 1.0
    st_arch["iron_gall_corrosion_prob"] = 0.10
    st_arch["l3_script_style"] = "cursive_kurrent"
    gt_c = render_score_handwritten(xml_path, st_arch, tmp_path / "custos.png", seed=3, page_w=1000, page_h=1400)
    assert gt_c["l3_script_style"] == "cursive_kurrent"
    assert gt_c["layer3_counts"]["custodes"] >= 1

    # 4. All new pad grids render cleanly without error
    for grid in ("green_pad_grid", "cyan_pad_grid", "faint_gray_lined", "freehand_ruled_pad"):
        st_g = modern_presets.get_modern_preset("modern_pencil_hb", jitter=False)
        st_g["paper_background_grid"] = grid
        render_score_handwritten(xml_path, st_g, tmp_path / f"grid_{grid}.png", seed=9, page_w=800, page_h=1000)

    # 5. Defensive guards: empty systems[0].staves & empty ev.staff_steps
    canvas = StrokeCanvas(400, 400, (0.95, 0.95, 0.95))
    empty_sys = SystemLayout(
        system_index=0, measure_start=0, measure_end=0, x_left=20.0, x_right=380.0, staves=[], bar_x_bounds=[]
    )
    _draw_page_furniture(
        canvas,
        ParsedScore(title="Empty", source_path="<mem>", parts=[]),
        [empty_sys],
        {"page_furniture_mode": "jazz_realbook_chart"},
        np.random.default_rng(0),
    )
    empty_note_score = ParsedScore(
        title="EmptySteps",
        source_path="<mem>",
        parts=[PartData(name="P1", staff_index=0, measures=[MeasureData(number=1, events=[NoteEvent([], [], "quarter")])])],
    )
    sample_e = render_sample(empty_note_score, "baroque_quill_neat", seed=1, page_w=600, page_h=800, tmp_dir=tmp_path)
    assert sample_e.image.size == (600, 800)
    assert "cursive_kurrent" in L3_SCRIPT_STYLES and "all_caps_copyist" in L3_SCRIPT_STYLES
