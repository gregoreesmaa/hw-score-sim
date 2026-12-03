"""Regression tests for v0.10.17 review fixes."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hw_score_sim import (
    FiguredBassEvent,
    HarmonyEvent,
    MeasureData,
    NoteEvent,
    ParsedScore,
    PartData,
    ScribeSampler,
    __version__,
    cli,
    export_dataset_sample,
    export_score_to_musicxml,
    get_style,
    layout_quirks,
    modern_presets,
    normalize_canonical_era,
    parse_score,
    profile_resolver,
    render_sample,
    render_score_handwritten,
    to_canonical_row,
)

_MINIMAL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""

_HARMONY_DEGREE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony placement="above">
        <root><root-step>G</root-step></root>
        <kind>dominant</kind>
        <bass><bass-step>B</bass-step></bass>
        <degree>
          <degree-value>9</degree-value>
          <degree-alter>1</degree-alter>
          <degree-type>add</degree-type>
        </degree>
        <degree>
          <degree-value>5</degree-value>
          <degree-alter>-1</degree-alter>
          <degree-type>alter</degree-type>
        </degree>
        <degree>
          <degree-value>3</degree-value>
          <degree-alter>0</degree-alter>
          <degree-type>subtract</degree-type>
        </degree>
      </harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_version_is_0_10_17() -> None:
    assert tuple(int(x) for x in __version__.split(".")) >= (0, 10, 17)


def test_margin_annotations_zeroed_on_non_ml_training_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. profile_resolver zeroes margin_annotations_prob by default even if style sets it
    st = dict(get_style("beethoven_hurried_autograph"))
    st["margin_annotations_prob"] = 1.0
    resolved = profile_resolver.resolve_page_and_expressive_profile(st)
    assert resolved["margin_annotations_prob"] == 0.0

    # Opt-in preserves explicit caller value
    resolved_opt = profile_resolver.resolve_page_and_expressive_profile(st, allow_decorative_overlays=True)
    assert resolved_opt["margin_annotations_prob"] == 1.0

    # 2. ScribeSampler historical branch zeroes margin_annotations_prob across presets
    for preset in ("clean_copyist", "wild_archive", "extreme_stress"):
        samp = ScribeSampler(preset=preset, master_seed=123, era="historical")
        for i in range(5):
            sampled, _ = samp.sample(f"hist_{i}", variant_idx=0)
            assert sampled["margin_annotations_prob"] == 0.0

    # 3. renderer.render_score_handwritten never calls draw_margin_annotations by default or with export_train_dir
    calls = []
    orig_draw = layout_quirks.draw_margin_annotations

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig_draw(*args, **kwargs)

    monkeypatch.setattr(layout_quirks, "draw_margin_annotations", _spy)

    xml_path = tmp_path / "min.musicxml"
    xml_path.write_text(_MINIMAL_XML, encoding="utf-8")

    noisy = dict(get_style("beethoven_hurried_autograph"))
    noisy["margin_annotations_prob"] = 1.0
    noisy["overlay_density"] = 0.0

    render_score_handwritten(xml_path, noisy, tmp_path / "default.png", seed=1, page_w=700, page_h=900, clean_paper=True)
    assert len(calls) == 0

    render_score_handwritten(
        xml_path,
        noisy,
        tmp_path / "train.png",
        seed=1,
        page_w=700,
        page_h=900,
        clean_paper=True,
        export_train_dir=tmp_path / "train_out",
        allow_decorative_overlays=True,
    )
    assert len(calls) == 0

    render_score_handwritten(
        xml_path,
        noisy,
        tmp_path / "optin.png",
        seed=1,
        page_w=700,
        page_h=900,
        clean_paper=True,
        allow_decorative_overlays=True,
    )
    assert len(calls) == 1


def test_harmony_degree_round_trip(tmp_path: Path) -> None:
    xml_path = tmp_path / "harm_deg.musicxml"
    xml_path.write_text(_HARMONY_DEGREE_XML, encoding="utf-8")

    parsed = parse_score(xml_path)
    harm = parsed.parts[0].measures[0].harmonies[0]
    assert harm.degrees == [("9", 1, "add"), ("5", -1, "alter"), ("3", 0, "subtract")]
    assert harm.text == "G7#9b5(no3)/B"

    rt_path = tmp_path / "harm_deg_rt.musicxml"
    export_score_to_musicxml(parsed, rt_path)

    root = ET.fromstring(rt_path.read_text(encoding="utf-8"))
    deg_els = root.findall(".//harmony/degree")
    assert len(deg_els) == 3

    reparsed = parse_score(rt_path)
    rharm = reparsed.parts[0].measures[0].harmonies[0]
    assert rharm.degrees == harm.degrees
    assert rharm.text == harm.text


def test_cli_era_modern_and_modern_era_ratio(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # --list-styles --era modern / 20c_21c
    rc = cli.main(["--list-styles", "--era", "modern"])
    assert rc == 0
    listed = [ln.strip() for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert listed == list(modern_presets.MODERN_PRESET_NAMES)

    xml_path = tmp_path / "cli_test.musicxml"
    xml_path.write_text(_MINIMAL_XML, encoding="utf-8")

    # --era 20c_21c renders modern presets
    out_mod = tmp_path / "out_mod"
    rc = cli.main(
        [
            "--input",
            str(xml_path),
            "--out-dir",
            str(out_mod),
            "--era",
            "20c_21c",
            "--styles",
            "modern_pencil_hb",
            "--page-w",
            "600",
            "--page-h",
            "800",
            "--clean-paper",
        ]
    )
    assert rc == 0
    j_mod = out_mod / "cli_test__modern_pencil_hb.json"
    assert j_mod.exists()
    p_mod = json.loads(j_mod.read_text(encoding="utf-8"))
    assert normalize_canonical_era(p_mod.get("era")) == "20c_21c"

    # --modern-era-ratio 1.0 uses ScribeSampler and produces 20c_21c era
    out_r1 = tmp_path / "out_r1"
    rc = cli.main(
        [
            "--input",
            str(xml_path),
            "--out-dir",
            str(out_r1),
            "--era",
            "all",
            "--modern-era-ratio",
            "1.0",
            "--styles",
            "slot1,slot2",
            "--page-w",
            "600",
            "--page-h",
            "800",
            "--clean-paper",
        ]
    )
    assert rc == 0
    jsons_r1 = sorted(out_r1.glob("*.json"))
    assert len(jsons_r1) == 2
    for jp in jsons_r1:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        assert normalize_canonical_era(payload.get("era")) == "20c_21c"

    # --modern-era-ratio 0.0 uses ScribeSampler historical pool
    out_r0 = tmp_path / "out_r0"
    rc = cli.main(
        [
            "--input",
            str(xml_path),
            "--out-dir",
            str(out_r0),
            "--era",
            "historical",
            "--modern-era-ratio",
            "0.0",
            "--styles",
            "slot1",
            "--page-w",
            "600",
            "--page-h",
            "800",
            "--clean-paper",
        ]
    )
    assert rc == 0
    jsons_r0 = sorted(out_r0.glob("*.json"))
    assert len(jsons_r0) == 1
    payload_r0 = json.loads(jsons_r0[0].read_text(encoding="utf-8"))
    assert payload_r0["historical_era"] is True
    assert normalize_canonical_era(payload_r0.get("era")) != "20c_21c"


def test_to_canonical_row_preserves_existing_fields(tmp_path: Path) -> None:
    sample = render_sample(
        _MINIMAL_XML,
        modern_presets.get_modern_preset("modern_pencil_hb", jitter=False),
        seed=5,
        page_w=700,
        page_h=900,
        tmp_dir=tmp_path,
    )
    sample.meta["canonical_row"]["layer_mask"] = 7
    sample.meta["canonical_row"]["domain"] = "real_hw"
    sample.meta["canonical_row"]["license"] = "MIT"
    sample.meta["canonical_row"]["capture"] = "photo"

    # Omitted kwargs preserve existing values
    preserved = to_canonical_row(sample.meta, image_path="custom.png")
    assert preserved["layer_mask"] == 7
    assert preserved["domain"] == "real_hw"
    assert preserved["license"] == "MIT"
    assert preserved["capture"] == "photo"
    assert preserved["image"] == "custom.png"

    # export_dataset_sample preserves them on disk
    written = export_dataset_sample(sample, tmp_path / "exp", "row0", formats=("canonical",))
    on_disk = json.loads(Path(written["canonical"]).read_text(encoding="utf-8"))
    assert on_disk["layer_mask"] == 7
    assert on_disk["domain"] == "real_hw"
    assert on_disk["license"] == "MIT"
    assert on_disk["capture"] == "photo"

    # Explicit kwargs still override
    overridden = to_canonical_row(
        sample.meta,
        layer_mask=3,
        domain="printed",
        license_id="Apache-2.0",
        capture="scan",
    )
    assert overridden["layer_mask"] == 3
    assert overridden["domain"] == "printed"
    assert overridden["license"] == "Apache-2.0"
    assert overridden["capture"] == "scan"


def test_figured_bass_double_accidentals_vertical_and_extend_only(tmp_path: Path) -> None:
    score = ParsedScore(
        title="FB Test",
        source_path="<mem>",
        parts=[
            PartData(
                name="Basso",
                staff_index=0,
                measures=[
                    MeasureData(
                        number=1,
                        events=[NoteEvent([0], [None], "whole")],
                        figured_bass=[
                            FiguredBassEvent(
                                beat_offset=0.0,
                                figures=["bb6", "x4", "6+", "+4", "5/"],
                                extend=False,
                                placement="below",
                            ),
                            FiguredBassEvent(
                                beat_offset=2.0,
                                figures=[],
                                extend=True,
                                placement="below",
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    out_xml = tmp_path / "fb_rt.musicxml"
    export_score_to_musicxml(score, out_xml)

    xml_txt = out_xml.read_text(encoding="utf-8")
    assert "<prefix>flat-flat</prefix>" in xml_txt
    assert "<prefix>double-sharp</prefix>" in xml_txt
    assert "<suffix>vertical</suffix>" in xml_txt
    assert "<prefix>vertical</prefix>" in xml_txt
    assert "<suffix>slash</suffix>" in xml_txt

    root = ET.fromstring(xml_txt)
    fb_els = root.findall(".//figured-bass")
    assert len(fb_els) == 2
    ext_only_figs = fb_els[1].findall("figure")
    assert len(ext_only_figs) == 1
    assert ext_only_figs[0].find("extend") is not None

    reparsed = parse_score(out_xml)
    fbs = reparsed.parts[0].measures[0].figured_bass
    assert len(fbs) == 2
    assert fbs[0].figures == ["bb6", "x4", "6+", "+4", "5/"]
    assert fbs[0].extend is False
    assert fbs[1].figures == []
    assert fbs[1].extend is True
