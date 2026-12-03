"""Unit tests for v0.10.4 post-PSF 1-2 px micro-grain, laid-wire anisotropy, and continuation clef/key omission."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hw_score_sim import layout_quirks, ml_export, modern_presets, realism_bench, renderer


_TWO_SYS_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Violin I</part-name></score-part>
  </part-list>
  <part id="P1">
    {measures}
  </part>
</score-partwise>
"""


def _make_multi_system_xml(n_measures: int = 16) -> str:
    blocks: list[str] = []
    pitches = [("D", 5), ("E", 5), ("F", 5), ("G", 5), ("A", 5), ("B", 4), ("C", 5), ("D", 5)]
    for m in range(1, n_measures + 1):
        attrs = ""
        if m == 1:
            attrs = (
                "<attributes>"
                "<divisions>1</divisions>"
                "<key><fifths>2</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef>"
                "</attributes>"
            )
        notes = []
        for k in range(4):
            step, octv = pitches[(m + k) % len(pitches)]
            alter = "<alter>1</alter>" if step in ("F", "C") else ""
            notes.append(
                f"<note><pitch><step>{step}</step>{alter}<octave>{octv}</octave></pitch>"
                "<duration>1</duration><type>quarter</type></note>"
            )
        blocks.append(f'<measure number="{m}">{attrs}{"".join(notes)}</measure>')
    return _TWO_SYS_MUSICXML.format(measures="\n".join(blocks))


def test_v0104_post_psf_micrograin_and_laid_wire_anisotropy() -> None:
    """Pure 1-2 px post-PSF micro-grain lifts HF rolloff cleanly and laid-wire ribbing adds positive H/V anisotropy."""
    paper_style = {
        "paper_rgb": (0.89, 0.84, 0.74),
        "paper_grain": 0.055,
        "paper_mottle": 0.095,
        "paper_mottle_lum_scale": 0.90,
        "bleed_through": 0.0,
        "eraser_smudge_prob": 0.0,
    }
    paper_base = layout_quirks.make_manuscript_paper(512, 512, paper_style, np.random.default_rng(707))
    paper_no_grain = paper_base.copy()
    paper_micro = paper_base.copy()
    paper_wired = paper_base.copy()

    renderer._apply_optical_scanner_mtf(paper_no_grain, sigma=0.67, grain_sigma=0.0, rng=np.random.default_rng(707))
    renderer._apply_optical_scanner_mtf(paper_micro, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(707), laid_wire_amp=0.0)
    renderer._apply_optical_scanner_mtf(paper_wired, sigma=0.67, grain_sigma=0.015, rng=np.random.default_rng(707), laid_wire_amp=0.0065)

    def _spec(buf: np.ndarray) -> np.ndarray:
        im = Image.fromarray((np.clip(buf, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize(
            (256, 256), Image.Resampling.LANCZOS
        )
        return realism_bench.extract_patch_bg_paper_spectrum(im)

    v_base = _spec(paper_no_grain)
    v_micro = _spec(paper_micro)
    v_wired = _spec(paper_wired)

    # Pure 1-2 px micro-grain lifts bg_fft_hf_rolloff without washing out mean reflectance
    assert float(v_micro[1]) > float(v_base[1]) + 0.20
    assert abs(float(paper_micro.mean()) - float(paper_no_grain.mean())) < 0.002
    # Laid-wire 1D horizontal ribbing lifts bg_fft_hv_aniso (idx 2) positively
    assert float(v_wired[2]) > float(v_micro[2]) + 0.10, (
        f"Expected laid-wire ribbing to lift bg_fft_hv_aniso: micro={v_micro[2]:.3f} vs wired={v_wired[2]:.3f}"
    )

    # Modern presets keep low paper_mottle so laid-wire anisotropy stays near-zero
    for name in modern_presets.MODERN_PRESET_NAMES:
        st = modern_presets.get_modern_preset(name)
        mottle_v = float(st.get("paper_mottle", 0.0))
        arch_frac = float(np.clip((mottle_v - 0.035) / 0.065, 0.0, 1.0))
        assert arch_frac <= 0.10, f"Expected near-zero laid-wire scaling on modern preset {name}, got {arch_frac:.3f}"


def test_v0104_omit_continuation_clefs_keys_opt_in_and_invariant(tmp_path: Path) -> None:
    """omit_continuation_clefs_keys=False is bit-identical to default; True omits left-margin clefs/keys on systems 2+."""
    xml_path = tmp_path / "quartet_vln1.musicxml"
    xml_path.write_text(_make_multi_system_xml(16), encoding="utf-8")

    out_default = tmp_path / "default.png"
    out_false = tmp_path / "explicit_false.png"
    out_true = tmp_path / "explicit_true.png"

    gt_def = renderer.render_score_handwritten(
        xml_path, "mozart_flowing_cursive", out_default, seed=123, clean_paper=True
    )
    gt_false = renderer.render_score_handwritten(
        xml_path, "mozart_flowing_cursive", out_false, seed=123, clean_paper=True, omit_continuation_clefs_keys=False
    )
    gt_true = renderer.render_score_handwritten(
        xml_path, "mozart_flowing_cursive", out_true, seed=123, clean_paper=True, omit_continuation_clefs_keys=True
    )

    arr_def = np.asarray(Image.open(out_default).convert("RGB"))
    arr_false = np.asarray(Image.open(out_false).convert("RGB"))
    arr_true = np.asarray(Image.open(out_true).convert("RGB"))

    # Default and explicit False must be 100% bit-identical
    assert np.array_equal(arr_def, arr_false)
    assert gt_def["omit_continuation_clefs_keys"] is False
    assert gt_false["omit_continuation_clefs_keys"] is False
    assert gt_true["omit_continuation_clefs_keys"] is True
    assert gt_true["omit_cont_header"] is True

    # Must have at least 2 active systems so continuation omission actually triggers
    active_systems = [s for s in gt_true["systems"] if not s.get("is_blank_prerule", False)]
    assert len(active_systems) >= 2

    # On System 2 (index 1), the left-margin clef+key region has strictly fewer dark ink pixels when omitted
    sys1 = active_systems[1]
    st0 = sys1["staves"][0]
    sp = float(st0["sp"])
    y_c = float(st0["y_center"])
    x_l = int(round(float(st0["x_left"])))
    y0 = max(0, int(round(y_c - 3.5 * sp)))
    y1 = min(arr_def.shape[0], int(round(y_c + 3.5 * sp)))
    x0 = max(0, x_l + int(round(0.2 * sp)))
    x1 = min(arr_def.shape[1], x_l + int(round(4.5 * sp)))

    ink_def = int((arr_def[y0:y1, x0:x1].mean(axis=2) < 200).sum())
    ink_true = int((arr_true[y0:y1, x0:x1].mean(axis=2) < 200).sum())
    assert ink_true < ink_def, (
        f"Expected fewer left-margin ink pixels on system 2 when omit_continuation_clefs_keys=True "
        f"(default={ink_def} vs omit={ink_true})"
    )

    # Via ml_export.render_sample, GT MusicXML for system 2 still preserves active clef & key context
    sample = ml_export.render_sample(
        xml_path,
        "mozart_flowing_cursive",
        seed=123,
        clean_paper=True,
        include_musicxml=True,
        omit_continuation_clefs_keys=True,
    )
    assert len(sample.musicxml_systems) >= 2
    assert "<fifths>2</fifths>" in sample.musicxml_systems[1]
    assert "<sign>G</sign>" in sample.musicxml_systems[1]
