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


def test_per_system_stochastic_omit_and_is_continuation_page(tmp_path: Path) -> None:
    """omit_cont_header_prob draws per-system both/clef-only/key-only on sys>=1; is_continuation_page skips sys0 header."""
    xml_path = tmp_path / "cont_mixed.musicxml"
    xml_path.write_text(_make_multi_system_xml(24), encoding="utf-8")

    # 1. Verify per-system stochastic omission (50% both, 25% clef-only, 25% key-only) across seeds on sys 1
    out_base = tmp_path / "base.png"
    gt_base = renderer.render_score_handwritten(
        xml_path, "mozart_flowing_cursive", out_base, seed=700, clean_paper=True, omit_cont_header_prob=0.0
    )
    arr_base = np.asarray(Image.open(out_base).convert("RGB"))
    active_base = [s for s in gt_base["systems"] if not s.get("is_blank_prerule", False)]
    assert len(active_base) >= 3

    sys1 = active_base[1]
    st0 = sys1["staves"][0]
    sp = float(st0["sp"])
    y_c = float(st0["y_center"])
    x_l = float(st0["x_left"])
    y0 = max(0, int(round(y_c - 3.5 * sp)))
    y1 = min(arr_base.shape[0], int(round(y_c + 3.5 * sp)))
    cx0 = max(0, int(round(x_l + 0.3 * sp)))
    cx1 = min(arr_base.shape[1], int(round(x_l + 2.2 * sp)))
    kx0 = min(arr_base.shape[1] - 1, int(round(x_l + 2.7 * sp)))
    kx1 = min(arr_base.shape[1], int(round(x_l + 4.8 * sp)))

    base_clef_ink = int((arr_base[y0:y1, cx0:cx1].mean(axis=2) < 180).sum())

    modes_seen = {"both": 0, "clef_only": 0, "key_only": 0}
    for s_idx in range(20):
        out_p = tmp_path / f"mix_{s_idx}.png"
        renderer.render_score_handwritten(
            xml_path,
            "mozart_flowing_cursive",
            out_p,
            seed=700 + s_idx,
            clean_paper=True,
            omit_cont_header_prob=1.0,
        )
        # Compare against same-seed baseline
        out_b = tmp_path / f"base_{s_idx}.png"
        gt_b = renderer.render_score_handwritten(
            xml_path,
            "mozart_flowing_cursive",
            out_b,
            seed=700 + s_idx,
            clean_paper=True,
            omit_cont_header_prob=0.0,
        )
        arr_o = np.asarray(Image.open(out_p).convert("RGB"))
        arr_b = np.asarray(Image.open(out_b).convert("RGB"))
        st_b = [s for s in gt_b["systems"] if not s.get("is_blank_prerule", False)][1]["staves"][0]
        sp_b = float(st_b["sp"])
        yc_b = float(st_b["y_center"])
        xl_b = float(st_b["x_left"])
        yb0, yb1 = max(0, int(round(yc_b - 3.5 * sp_b))), min(arr_b.shape[0], int(round(yc_b + 3.5 * sp_b)))
        c_o = int((arr_o[yb0:yb1, int(round(xl_b + 0.3 * sp_b)) : int(round(xl_b + 2.2 * sp_b))].mean(axis=2) < 180).sum())
        c_b = int((arr_b[yb0:yb1, int(round(xl_b + 0.3 * sp_b)) : int(round(xl_b + 2.2 * sp_b))].mean(axis=2) < 180).sum())
        k_o = int((arr_o[yb0:yb1, int(round(xl_b + 2.7 * sp_b)) : int(round(xl_b + 4.8 * sp_b))].mean(axis=2) < 180).sum())
        k_b = int((arr_b[yb0:yb1, int(round(xl_b + 2.7 * sp_b)) : int(round(xl_b + 4.8 * sp_b))].mean(axis=2) < 180).sum())
        clef_omitted = c_o < (c_b - 15)
        # Note: when clef is omitted, key shifts left, so compare total clef+key region ink!
        tot_o = int((arr_o[yb0:yb1, int(round(xl_b + 0.3 * sp_b)) : int(round(xl_b + 4.8 * sp_b))].mean(axis=2) < 180).sum())
        tot_b = int((arr_b[yb0:yb1, int(round(xl_b + 0.3 * sp_b)) : int(round(xl_b + 4.8 * sp_b))].mean(axis=2) < 180).sum())
        if clef_omitted:
            if tot_o < (c_b * 0.5 + tot_b * 0.35):
                modes_seen["both"] += 1
            else:
                modes_seen["clef_only"] += 1
        elif k_o < (k_b - 10):
            modes_seen["key_only"] += 1

    assert modes_seen["both"] >= 4
    assert modes_seen["clef_only"] >= 1
    assert modes_seen["key_only"] >= 1
    assert sum(modes_seen.values()) == 20

    # 2. Verify is_continuation_page=True omits opening clef/key/time-sig on sys 0 while preserving GT
    out_cont = tmp_path / "cont_page2.png"
    gt_cont = renderer.render_score_handwritten(
        xml_path,
        "mozart_flowing_cursive",
        out_cont,
        seed=700,
        clean_paper=True,
        is_continuation_page=True,
    )
    assert gt_cont["is_continuation_page"] is True
    assert gt_cont["omit_cont_header"] is True
    arr_cont = np.asarray(Image.open(out_cont).convert("RGB"))
    st0_sys0 = active_base[0]["staves"][0]
    sp0 = float(st0_sys0["sp"])
    yc0 = float(st0_sys0["y_center"])
    xl0 = float(st0_sys0["x_left"])
    y0_0 = max(0, int(round(yc0 - 3.5 * sp0)))
    y1_0 = min(arr_base.shape[0], int(round(yc0 + 3.5 * sp0)))
    hdr_ink_base = int((arr_base[y0_0:y1_0, int(round(xl0 + 0.3 * sp0)) : int(round(xl0 + 3.0 * sp0))].mean(axis=2) < 180).sum())
    hdr_ink_cont = int((arr_cont[y0_0:y1_0, int(round(xl0 + 0.3 * sp0)) : int(round(xl0 + 3.0 * sp0))].mean(axis=2) < 180).sum())
    assert hdr_ink_cont < hdr_ink_base - 40
    assert base_clef_ink > 20
