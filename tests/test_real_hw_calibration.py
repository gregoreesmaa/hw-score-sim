"""CPU-only unit tests for zero-label Real-HW calibration & Beer-Lambert paper compositing.

Covers:
1. ``scripts/extract_real_hw_distributions.py``:
   - Era-stratified extraction (``<=18c``, ``19c``, ``20c_21c``) of macro-layout
     margins, ``sp / page_h``, ``staff_slope_deg``, ``staff_curve_px``,
     CIE L*a*b* / RGB contrast stats, and verso bleed-through residual.
   - ``VARIANCE.md §5.1`` anti-collapse ``variance_ratio in [0.85, 1.25]`` & ``min_std_floor``.
   - Blank-margin ``256x256`` paper-patch bank extraction: rejects inked crops &
     non-Tier-1 licenses, accepts clean blank archival margins, writes ``paper_patches_manifest.jsonl``.
2. ``hw_score_sim.real_hw_calibration`` integration:
   - Loading calibrated presets (both empirical & CMA-ES formats) via
     ``HWSIM_CALIBRATED_PRESET`` env var and explicit parameters.
   - Strict ``>= 25%`` raw broad-prior uncalibrated anchor preservation.
   - Beer-Lambert multiplicative paper compositing preserving 100% of 1-px
     staccato dots & ledger lines with zero neural/VAE artifacts, plus
     end-to-end ``render_score_handwritten`` integration with ``HWSIM_REAL_PAPER_BANK``.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Hard CPU-only guard
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_real_hw_distributions as extractor  # noqa: E402
from hw_score_sim import (  # noqa: E402
    MIN_RAW_ANCHOR_PROB,
    composite_ink_onto_paper_beer_lambert,
    parse_score,
    render_sample,
    render_score_handwritten,
    resolve_page_and_expressive_profile,
    sample_random_scribe,
)
from hw_score_sim import real_hw_calibration as cal  # noqa: E402
from hw_score_sim.real_hw_calibration import (  # noqa: E402
    clamp_raw_anchor_prob,
    load_calibrated_preset,
    load_real_paper_bank,
    resolve_calibrated_knobs_for_era,
    sample_calibrated_style_overrides,
    sample_real_paper_patch,
)

try:
    from examples._sample_score import SAMPLE_SCORE_MUSICXML
except Exception:  # pragma: no cover
    SAMPLE_SCORE_MUSICXML = None


def _make_synthetic_page(
    width: int = 900,
    height: int = 1200,
    *,
    ml_frac: float = 0.10,
    mr_frac: float = 0.08,
    mt_frac: float = 0.12,
    mb_frac: float = 0.09,
    sp_px: float = 12.0,
    slope_deg: float = 0.0,
    curve_px: float = 0.0,
    paper_rgb: tuple[float, float, float] = (0.92, 0.87, 0.77),
    ink_rgb: tuple[float, float, float] = (0.14, 0.11, 0.09),
    verso_alpha: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Create a synthetic page with known margins, sp, slope, parabolic curve, and optional verso bleed."""
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, 0.012, size=(height, width, 3)).astype(np.float32)
    img = np.clip(np.asarray(paper_rgb, dtype=np.float32)[None, None, :] + noise, 0.0, 1.0)

    x0 = int(round(width * ml_frac))
    x1 = int(round(width * (1.0 - mr_frac)))
    y0 = int(round(height * mt_frac))
    y1 = int(round(height * (1.0 - mb_frac)))

    if verso_alpha > 0.0:
        for vy in range(y0 + 18, y1 - 18, int(round(sp_px * 6.5))):
            img[vy : vy + 4, x0 + 20 : x1 - 20, :] *= float(1.0 - verso_alpha)

    xs = np.arange(x0, x1 + 1, dtype=np.float64)
    x_mid = 0.5 * (x0 + x1)
    half_w = max(1.0, 0.5 * (x1 - x0))
    u = (xs - x_mid) / half_w
    dy_curve = curve_px * (u * u) + math.tan(math.radians(slope_deg)) * (xs - x_mid)

    ink_arr = np.asarray(ink_rgb, dtype=np.float32)
    sys_step = max(int(round(sp_px * 9.5)), 70)
    y_centers = list(range(int(round(y0 + 2.0 * sp_px)), int(round(y1 - 2.0 * sp_px)), sys_step))
    if not y_centers:
        y_centers = [int(round(0.5 * (y0 + y1)))]

    for yc in y_centers:
        for li in range(-2, 3):
            ys_f = yc + li * sp_px + dy_curve
            ys_i = np.round(ys_f).astype(np.int32)
            for xi, yi in zip(xs.astype(np.int32), ys_i):
                if 1 <= yi < height - 1:
                    img[yi : yi + 2, xi, :] = ink_arr
        # Add noteheads & vertical stems inside the system
        for nx in range(x0 + 24, x1 - 24, 38):
            u_n = (nx - x_mid) / half_w
            ny = int(round(yc + curve_px * (u_n * u_n) + math.tan(math.radians(slope_deg)) * (nx - x_mid)))
            y_lo, y_hi = max(0, ny - 4), min(height, ny + 5)
            x_lo, x_hi = max(0, nx - 5), min(width, nx + 6)
            img[y_lo:y_hi, x_lo:x_hi, :] = ink_arr
            img[max(0, ny - int(round(2.5 * sp_px))) : ny, min(width - 2, nx + 4) : min(width, nx + 6), :] = ink_arr

    return np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def test_extract_distributions_and_anti_collapse(tmp_path: Path) -> None:
    """Verify era-stratified metric extraction, macro-layout recovery, and §5.1 anti-collapse."""
    pages_spec = [
        ("le_18c", "PDM-1.0", 0.11, 0.09, 0.13, 0.10, 12.0, 1.1, 4.5, (0.89, 0.83, 0.71), 0.12, 10),
        ("<=18c", "CC0-1.0", 0.10, 0.10, 0.11, 0.09, 11.0, -0.8, 3.2, (0.90, 0.84, 0.73), 0.08, 11),
        ("19c", "CC-BY-4.0", 0.08, 0.08, 0.10, 0.08, 13.0, 0.6, 2.0, (0.93, 0.89, 0.80), 0.05, 12),
        ("20c_21c", "CC0", 0.06, 0.06, 0.08, 0.07, 14.0, -0.3, 0.5, (0.96, 0.96, 0.94), 0.00, 13),
    ]
    manifest_rows = []
    for idx, (era, lic, ml, mr, mt, mb, sp, slope, curve, p_rgb, verso, seed) in enumerate(pages_spec):
        arr = _make_synthetic_page(
            width=900,
            height=1200,
            ml_frac=ml,
            mr_frac=mr,
            mt_frac=mt,
            mb_frac=mb,
            sp_px=sp,
            slope_deg=slope,
            curve_px=curve,
            paper_rgb=p_rgb,
            verso_alpha=verso,
            seed=seed,
        )
        img_p = tmp_path / f"page_{idx}.png"
        Image.fromarray(arr, mode="RGB").save(img_p)
        manifest_rows.append({"image_path": str(img_p), "era": era, "license": lic, "source": f"src_{idx}"})

    # Verify single-page metric accuracy on page 0 (slope=1.1 deg, curve=4.5 px, sp=12.0)
    m0 = extractor.extract_page_metrics(Image.open(manifest_rows[0]["image_path"]))
    assert abs(m0["margin_left_frac"] - 0.11) < 0.025
    assert abs(m0["margin_right_frac"] - 0.09) < 0.025
    assert abs(m0["margin_top_frac"] - 0.13) < 0.025
    assert abs(m0["sp_over_page_h"] - (12.0 / 1200.0)) < 0.002
    assert abs(m0["staff_slope_deg"] - 1.1) < 0.45
    assert abs(m0["staff_curve_px"] - 4.5) < 2.0
    assert m0["delta_e_ink_paper"] > 35.0
    assert m0["michelson_contrast"] > 0.55
    assert m0["verso_bleed_residual"] > 0.01

    manifest_p = tmp_path / "manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    out_json = tmp_path / "calibration.json"
    res = extractor.extract_real_hw_distributions(
        manifest_path=manifest_p,
        out_json=out_json,
        workers=2,
        seed=42,
    )
    assert out_json.exists()
    assert res["n_pages"] == 4
    assert set(["<=18c", "19c", "20c_21c", "all"]).issubset(res["eras"].keys())

    # VARIANCE.md §5.1 anti-collapse checks
    for stratum in ("<=18c", "19c", "20c_21c", "all"):
        ac = res["eras"][stratum]["anti_collapse"]
        assert ac["passed"] is True
        assert 0.85 <= ac["variance_ratio"] <= 1.25
        for k, spec in res["eras"][stratum]["macro_layout"].items():
            assert spec["std"] >= spec["min_std_floor"] - 1e-9, f"{stratum}.{k} collapsed: {spec}"


def test_blank_margin_paper_patch_extraction_and_ink_rejection(tmp_path: Path) -> None:
    """Reject inked crops and non-Tier-1 pages; accept clean blank archival margins."""
    rng = np.random.default_rng(7)
    clean_patch = np.clip(
        np.array([0.90, 0.85, 0.74], dtype=np.float32)[None, None, :]
        + rng.normal(0.0, 0.012, size=(256, 256, 3)).astype(np.float32),
        0.0,
        1.0,
    )
    ok_clean, diag_clean = extractor.verify_blank_paper_patch(clean_patch)
    assert ok_clean is True, f"Clean paper patch rejected unexpectedly: {diag_clean}"

    # Inked crop with a 1-px horizontal staff line must be rejected
    inked_staff = clean_patch.copy()
    inked_staff[128, 20:236, :] = np.array([0.12, 0.10, 0.08], dtype=np.float32)
    ok_staff, _ = extractor.verify_blank_paper_patch(inked_staff)
    assert ok_staff is False

    # Inked crop with a small notehead/dot cluster must be rejected
    inked_dot = clean_patch.copy()
    inked_dot[100:106, 100:106, :] = np.array([0.10, 0.08, 0.07], dtype=np.float32)
    ok_dot, _ = extractor.verify_blank_paper_patch(inked_dot)
    assert ok_dot is False

    # Full page extraction: 1 Tier-1 commercial-clean page + 1 CC-BY-NC page (must be excluded)
    p_tier1 = _make_synthetic_page(
        width=1100, height=1400, ml_frac=0.28, mr_frac=0.28, mt_frac=0.25, mb_frac=0.25, seed=21
    )
    p_nc = _make_synthetic_page(
        width=1100, height=1400, ml_frac=0.28, mr_frac=0.28, mt_frac=0.25, mb_frac=0.25, seed=22
    )
    fp1 = tmp_path / "tier1.png"
    fp2 = tmp_path / "nc_only.png"
    Image.fromarray(p_tier1, mode="RGB").save(fp1)
    Image.fromarray(p_nc, mode="RGB").save(fp2)

    m_path = tmp_path / "pages.jsonl"
    m_path.write_text(
        json.dumps({"image_path": str(fp1), "era": "19c", "license": "PDM-1.0", "source": "imslp_pd"})
        + "\n"
        + json.dumps({"image_path": str(fp2), "era": "19c", "license": "CC-BY-NC-4.0", "source": "nc_src"})
        + "\n",
        encoding="utf-8",
    )

    bank_dir = tmp_path / "paper_bank"
    out_json = tmp_path / "cal.json"
    res = extractor.extract_real_hw_distributions(
        manifest_path=m_path,
        out_json=out_json,
        extract_paper_patches_dir=bank_dir,
        patch_size=256,
        patches_per_page=3,
        workers=1,
        seed=42,
    )
    assert res["paper_patches"]["count"] >= 1
    patch_manifest = bank_dir / "paper_patches_manifest.jsonl"
    assert patch_manifest.exists()
    rows = [json.loads(ln) for ln in patch_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == res["paper_patches"]["count"]
    for row in rows:
        assert row["source"] == "imslp_pd"  # CC-BY-NC page strictly excluded
        assert row["tier"] == "tier1"
        p_arr = np.asarray(Image.open(row["patch_path"]).convert("RGB"), dtype=np.float32) / 255.0
        assert p_arr.shape == (256, 256, 3)
        ok_p, _ = extractor.verify_blank_paper_patch(p_arr)
        assert ok_p is True


def test_calibrated_preset_loading_and_raw_anchor_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibrated preset loads via env var / param and strictly preserves >= 25% raw anchors."""
    # Even if caller asks for < 0.25, floor enforces >= 0.25
    assert clamp_raw_anchor_prob(0.0) == pytest.approx(MIN_RAW_ANCHOR_PROB)
    assert clamp_raw_anchor_prob(0.10) == pytest.approx(MIN_RAW_ANCHOR_PROB)
    assert clamp_raw_anchor_prob(None) >= MIN_RAW_ANCHOR_PROB

    preset = {
        "schema_version": "1.0",
        "era": "all",
        "eras": {
            "19c": {
                "macro_layout": {
                    "margin_left_frac": {"mean": 0.14, "std": 0.01, "min": 0.025, "max": 0.20, "min_std_floor": 0.014},
                    "sp_over_page_h": {"mean": 0.011, "std": 0.001, "min": 0.0035, "max": 0.030, "min_std_floor": 0.001},
                    "staff_curve_px": {"mean": 5.5, "std": 1.2, "min": 0.0, "max": 16.0, "min_std_floor": 1.28},
                },
                "knobs": {
                    "wobble_px": {"mean": 2.4, "std": 0.35, "min": 0.0, "max": 4.0, "min_std_floor": 0.32},
                },
            }
        },
        "knobs": {
            "wobble_px": {"mean": 2.4, "std": 0.35, "min": 0.0, "max": 4.0, "min_std_floor": 0.32},
        },
    }
    preset_path = tmp_path / "hwsim_calibrated_preset.json"
    preset_path.write_text(json.dumps(preset), encoding="utf-8")
    monkeypatch.setenv("HWSIM_CALIBRATED_PRESET", str(preset_path))

    # 1. Check >= 25% raw broad-prior anchor preservation across 200 seeds (even with raw_anchor_prob=0.10)
    base_min = {"name": "test_19c", "era": "romantic", "paper_rgb": (0.93, 0.89, 0.80), "ink_rgb": (0.14, 0.11, 0.09)}
    modes = []
    for s in range(200):
        prof = resolve_page_and_expressive_profile(
            base_min,
            raw_anchor_prob=0.10,  # clamped to >= 0.25!
            calibration_seed=s,
        )
        modes.append(prof["_calibration_mode"])
    raw_frac = modes.count("raw_broad_prior") / len(modes)
    cal_frac = modes.count("calibrated") / len(modes)
    assert raw_frac >= 0.25, f"Expected >= 25% raw anchors, got {raw_frac:.3f}"
    assert cal_frac >= 0.50

    # 2. Check sample_random_scribe also honors env var and preserves >= 25% raw anchors
    rng = np.random.default_rng(123)
    scribe_modes = [sample_random_scribe(rng)["_calibration_mode"] for _ in range(120)]
    assert scribe_modes.count("raw_broad_prior") / len(scribe_modes) >= 0.25

    # 3. Explicit key in style dict must NEVER be overwritten by calibrated preset
    locked = resolve_page_and_expressive_profile(
        {**base_min, "margin_left_frac": 0.042},
        raw_anchor_prob=0.25,
        calibration_seed=1,
    )
    assert locked["margin_left_frac"] == pytest.approx(0.042)

    # 4. End-to-end render_score_handwritten honors HWSIM_CALIBRATED_PRESET & records calibration_mode
    if SAMPLE_SCORE_MUSICXML is not None:
        xml_p = tmp_path / "cal_score.musicxml"
        xml_p.write_text(SAMPLE_SCORE_MUSICXML, encoding="utf-8")
        seen_modes = set()
        for s in range(12):
            gt = render_score_handwritten(
                parse_score(xml_p),
                "chopin_delicate_salon",
                tmp_path / f"cal_{s}.png",
                seed=s,
                page_w=512,
                page_h=640,
            )
            seen_modes.add(gt["style_metadata"]["calibration_mode"])
        assert seen_modes == {"raw_broad_prior", "calibrated"}


def test_beer_lambert_compositing_preserves_1px_staccato_and_ledger_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beer-Lambert compositing must preserve 100% of 1-px dark dots & ledger lines with zero blur."""
    h, w = 256, 256
    clean = np.ones((h, w, 3), dtype=np.float32)

    # Place isolated 1-px staccato dots and 1-px horizontal ledger lines
    dot_coords = [(40, 55), (90, 120), (145, 180), (200, 75)]
    for y, x in dot_coords:
        clean[y, x, :] = np.array([0.04, 0.04, 0.04], dtype=np.float32)
    # 1-px ledger line at y=160, x=60..110
    clean[160, 60:110, :] = np.array([0.06, 0.06, 0.06], dtype=np.float32)

    rng = np.random.default_rng(99)
    paper = np.clip(
        np.array([0.89, 0.84, 0.72], dtype=np.float32)[None, None, :]
        + rng.normal(0.0, 0.018, size=(h, w, 3)).astype(np.float32),
        0.55,
        0.99,
    )

    comp = composite_ink_onto_paper_beer_lambert(clean, paper)
    assert comp.shape == (h, w, 3)
    assert comp.dtype == np.float32

    # 100% of 1-px staccato dots remain strictly dark with zero spatial blur onto neighbors
    for y, x in dot_coords:
        assert float(comp[y, x].mean()) < 0.05
        # Neighboring paper pixel must remain untouched paper!
        assert np.allclose(comp[y, x + 1], paper[y, x + 1], atol=1e-6)

    # 100% of 1-px ledger line pixels preserved pixel-for-pixel
    assert np.all(comp[160, 60:110].mean(axis=1) < 0.07)
    assert np.allclose(comp[159, 60:110], paper[159, 60:110], atol=1e-6)
    assert np.allclose(comp[161, 60:110], paper[161, 60:110], atol=1e-6)

    # End-to-end renderer + ml_export integration with HWSIM_REAL_PAPER_BANK
    if SAMPLE_SCORE_MUSICXML is not None:
        bank_dir = tmp_path / "bank"
        bank_dir.mkdir()
        patch_path = bank_dir / "paper_patch_0.png"
        Image.fromarray(np.clip(paper * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8), mode="RGB").save(patch_path)
        manifest_p = bank_dir / "paper_patches_manifest.jsonl"
        manifest_p.write_text(
            json.dumps({"patch_path": str(patch_path), "era": "19c", "tier": "tier1"}) + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HWSIM_REAL_PAPER_BANK", str(bank_dir))

        xml_p = tmp_path / "score.musicxml"
        xml_p.write_text(SAMPLE_SCORE_MUSICXML, encoding="utf-8")
        out_png = tmp_path / "rendered_real_paper.png"
        gt = render_score_handwritten(
            parse_score(xml_p),
            "chopin_delicate_salon",
            out_png,
            seed=42,
            page_w=640,
            page_h=800,
        )
        assert out_png.exists()
        assert gt["style_metadata"]["real_paper_patch"] == str(patch_path)

        sample = render_sample(SAMPLE_SCORE_MUSICXML, "chopin_delicate_salon", seed=43, page_w=512, page_h=640, include_musicxml=False)
        assert sample.image.size == (512, 640)


def test_is_tier1_commercial_clean_accepts_pdm_urls_cc0_and_pdm_prefixes() -> None:
    """Tier-1 commercial-clean filter accepts PDM 1.0 URLs, CC0 1.0, and 'PDM 1.0 (...)' prefixes."""
    accepted_licenses = [
        "https://creativecommons.org/publicdomain/mark/1.0/",
        "http://creativecommons.org/publicdomain/mark/1.0/deed.en",
        "creativecommons.org/publicdomain/mark/1.0",
        "CC0 1.0",
        "cc0 1.0",
        "CC0 1.0 Universal",
        "PDM 1.0 (IMSLP)",
        "pdm 1.0 (Public Domain Mark)",
        "PDM 1.0 (France / BnF)",
    ]
    for lic in accepted_licenses:
        assert extractor.is_tier1_commercial_clean({"license": lic}) is True, f"False rejection for {lic!r}"

    rejected_rows = [
        {"license": "CC-BY-NC-4.0"},
        {"license": "CC-BY-ND-4.0"},
        {"license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"},
        {"license": "All Rights Reserved"},
        {"license": "unknown"},
        {"license": "PDM 1.0 (IMSLP)", "private_train_art4": True},
        {"license": "CC0 1.0", "is_art4": True},
    ]
    for row in rejected_rows:
        assert extractor.is_tier1_commercial_clean(row) is False, f"False acceptance for {row!r}"


def test_default_patch_size_is_128(tmp_path: Path) -> None:
    """Default blank-margin patch size must be 128 across CLI, API, and end-to-end extraction."""
    args = extractor.parse_args(["--out-json", str(tmp_path / "out.json")])
    assert args.patch_size == 128
    assert inspect.signature(extractor.extract_real_hw_distributions).parameters["patch_size"].default == 128
    assert inspect.signature(extractor.extract_blank_margin_patches_from_page).parameters["patch_size"].default == 128

    # Narrow 17% margins on 900x1200 (~153px) fail 256x256 but yield clean 128x128 patches by default
    page = _make_synthetic_page(
        width=900, height=1200, ml_frac=0.17, mr_frac=0.17, mt_frac=0.16, mb_frac=0.16, seed=77
    )
    img_p = tmp_path / "narrow_margin.png"
    Image.fromarray(page, mode="RGB").save(img_p)
    m_path = tmp_path / "manifest.jsonl"
    m_path.write_text(
        json.dumps({"image_path": str(img_p), "era": "19c", "license": "CC0 1.0", "source": "test_src"}) + "\n",
        encoding="utf-8",
    )

    bank_dir = tmp_path / "bank_128"
    res = extractor.extract_real_hw_distributions(
        manifest_path=m_path,
        out_json=tmp_path / "cal_128.json",
        extract_paper_patches_dir=bank_dir,
        patches_per_page=2,
        workers=1,
        seed=42,
    )
    assert res["paper_patches"]["patch_size"] == 128
    assert res["paper_patches"]["count"] >= 1
    rows = [json.loads(ln) for ln in (bank_dir / "paper_patches_manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows[0]["width"] == 128 and rows[0]["height"] == 128
    p_arr = np.asarray(Image.open(rows[0]["patch_path"]).convert("RGB"))
    assert p_arr.shape == (128, 128, 3)


def test_load_manifest_rows_weighted_subsampling_and_uniform_fallback(tmp_path: Path) -> None:
    """Honor cluster_inv_sqrt_weight / sample_weight when subsampling; keep uniform fallback when absent."""
    img_paths = []
    for i in range(25):
        fp = tmp_path / f"p_{i:02d}.png"
        Image.new("RGB", (16, 16), (240, 235, 220)).save(fp)
        img_paths.append(fp)

    # 20 rows in one heavy cluster (weight 0.005) vs 5 unique rows (weight 1.0)
    weighted_rows = []
    for i, fp in enumerate(img_paths):
        w = 1.0 if i < 5 else 0.005
        weighted_rows.append({"image_path": str(fp), "era": "19c", "cluster_inv_sqrt_weight": w, "idx": i})
    m_weighted = tmp_path / "weighted.jsonl"
    m_weighted.write_text("\n".join(json.dumps(r) for r in weighted_rows) + "\n", encoding="utf-8")

    # Deterministic for fixed seed, without replacement, and heavily favors weight=1.0 rows
    s1 = extractor._load_manifest_rows(manifest_path=m_weighted, max_pages=5, seed=123)
    s2 = extractor._load_manifest_rows(manifest_path=m_weighted, max_pages=5, seed=123)
    assert [r["idx"] for r in s1] == [r["idx"] for r in s2]
    assert len({r["idx"] for r in s1}) == 5

    hi_weight_hits = 0
    for seed in range(20):
        picked = extractor._load_manifest_rows(manifest_path=m_weighted, max_pages=5, seed=seed)
        assert len(picked) == 5
        assert len({r["idx"] for r in picked}) == 5
        hi_weight_hits += sum(1 for r in picked if r["idx"] < 5)
    # Expected under uniform is 20 * 5 * (5/25) = 20; under weighted ~90+
    assert hi_weight_hits >= 80, f"Weighted subsampling did not favor high-weight rows: {hi_weight_hits}/100"

    # Also honors sample_weight fallback when cluster_inv_sqrt_weight is absent
    sw_rows = [{"image_path": str(fp), "era": "19c", "sample_weight": (1.0 if i < 5 else 0.0), "idx": i} for i, fp in enumerate(img_paths)]
    m_sw = tmp_path / "sample_weight.jsonl"
    m_sw.write_text("\n".join(json.dumps(r) for r in sw_rows) + "\n", encoding="utf-8")
    picked_sw = extractor._load_manifest_rows(manifest_path=m_sw, max_pages=5, seed=7)
    assert [r["idx"] for r in picked_sw] == [0, 1, 2, 3, 4]

    # Uniform fallback when no weights are present matches deterministic permutation
    unweighted_rows = [{"image_path": str(fp), "era": "19c", "idx": i} for i, fp in enumerate(img_paths)]
    m_unweighted = tmp_path / "unweighted.jsonl"
    m_unweighted.write_text("\n".join(json.dumps(r) for r in unweighted_rows) + "\n", encoding="utf-8")
    picked_u = extractor._load_manifest_rows(manifest_path=m_unweighted, max_pages=5, seed=42)
    expected_idx = sorted(int(i) for i in np.random.default_rng(42).permutation(25)[:5])
    assert [r["idx"] for r in picked_u] == expected_idx


def test_summarize_knob_anti_collapse_uses_prior_std_reference() -> None:
    """variance_ratio must measure calibrated_std / ref_std (prior_std), not 1.0 tautology."""
    lo, hi, prior_std = extractor.KNOB_BOUNDS_AND_PRIOR_STD["margin_left_frac"]
    min_floor = 0.08 * (hi - lo)
    ref_std = max(float(prior_std), min_floor, 1e-9)

    # Collapsed empirical std (0.0) clamps up to max(min_floor, 0.85 * ref_std) -> vr == 0.85
    collapsed = extractor.summarize_knob_with_anti_collapse([0.10, 0.10, 0.10, 0.10], "margin_left_frac")
    assert collapsed["raw_empirical_std"] == pytest.approx(0.0)
    assert collapsed["std"] == pytest.approx(max(min_floor, 0.85 * ref_std), abs=1e-6)
    assert collapsed["variance_ratio"] == pytest.approx(collapsed["std"] / ref_std, abs=1e-5)
    assert collapsed["variance_ratio"] == pytest.approx(0.85, abs=1e-5)

    # Over-dispersed empirical std clamps down to 1.25 * ref_std -> vr == 1.25
    over = extractor.summarize_knob_with_anti_collapse([lo, lo, hi, hi], "margin_left_frac")
    assert over["raw_empirical_std"] > 1.25 * ref_std
    assert over["std"] == pytest.approx(1.25 * ref_std, abs=1e-6)
    assert over["variance_ratio"] == pytest.approx(1.25, abs=1e-5)

    # In-band empirical std (~1.05 * prior_std) stays unclipped with exact vr != 1.0
    target_sd = 1.05 * prior_std
    # Construct 2-element sample with ddof=1 std == target_sd: |[m-d, m+d]| -> std = sqrt(2)*d
    d = target_sd / math.sqrt(2.0)
    in_band = extractor.summarize_knob_with_anti_collapse([0.10 - d, 0.10 + d], "margin_left_frac")
    assert in_band["std"] == pytest.approx(target_sd, abs=1e-5)
    assert in_band["variance_ratio"] == pytest.approx(1.05, abs=1e-4)


def test_extract_page_metrics_flat_uniform_images_no_nan() -> None:
    """Flat/uniform bright or dark images must never emit NaN in ink/paper color stats."""
    for rgb_val in ((240, 238, 232), (24, 24, 24), (128, 128, 128)):
        flat = np.full((128, 128, 3), rgb_val, dtype=np.uint8)
        m = extractor.extract_page_metrics(flat)
        for key in ("delta_e_ink_paper", "michelson_contrast", "paper_luminance", "ink_luminance"):
            assert math.isfinite(m[key]), f"{key} not finite for {rgb_val}: {m[key]}"
        for vec_key in ("paper_rgb_mean", "ink_rgb_mean", "paper_lab_mean", "ink_lab_mean"):
            assert all(math.isfinite(v) for v in m[vec_key]), f"{vec_key} has NaN for {rgb_val}: {m[vec_key]}"


def test_resolve_calibrated_knobs_merges_top_level_cmaes_knobs_with_era_overrides() -> None:
    """Top-level CMA-ES preset['knobs'] must survive as base defaults under era macro_layout & knobs."""
    preset = {
        "knobs": {
            "stroke_scale": {"mean": 1.12, "std": 0.12, "min": 0.5, "max": 1.8},
            "nib_min_ratio": {"mean": 0.35, "std": 0.08, "min": 0.1, "max": 0.9},
            "wobble_px": {"mean": 1.80, "std": 0.30, "min": 0.0, "max": 4.0},
        },
        "eras": {
            "19c": {
                "macro_layout": {
                    "margin_left_frac": {"mean": 0.13, "std": 0.02, "min": 0.025, "max": 0.20},
                },
                "knobs": {
                    "wobble_px": {"mean": 2.45, "std": 0.35, "min": 0.0, "max": 4.0},
                },
                "color_stats": {"paper_rgb": {"mean": [0.91, 0.87, 0.78], "std": [0.02, 0.02, 0.02]}},
            },
            "all": {
                "macro_layout": {
                    "margin_left_frac": {"mean": 0.10, "std": 0.02, "min": 0.025, "max": 0.20},
                },
            },
        },
    }
    knobs_19c, cs_19c = resolve_calibrated_knobs_for_era(preset, "19c")
    assert "stroke_scale" in knobs_19c and knobs_19c["stroke_scale"]["mean"] == pytest.approx(1.12)
    assert "nib_min_ratio" in knobs_19c and knobs_19c["nib_min_ratio"]["mean"] == pytest.approx(0.35)
    assert "margin_left_frac" in knobs_19c and knobs_19c["margin_left_frac"]["mean"] == pytest.approx(0.13)
    assert knobs_19c["wobble_px"]["mean"] == pytest.approx(2.45)  # era knob overrides top-level knob
    assert cs_19c is not None and cs_19c["paper_rgb"]["mean"][0] == pytest.approx(0.91)

    # Era missing from eras_block falls back to eras["all"] while preserving top-level CMA-ES knobs
    knobs_20c, _ = resolve_calibrated_knobs_for_era(preset, "20c_21c")
    assert knobs_20c["stroke_scale"]["mean"] == pytest.approx(1.12)
    assert knobs_20c["wobble_px"]["mean"] == pytest.approx(1.80)
    assert knobs_20c["margin_left_frac"]["mean"] == pytest.approx(0.10)


def test_tablet_stylus_and_dark_mode_short_circuit_calibration() -> None:
    """modern_tablet_stylus / tablet_dark / is_tablet_stylus must bypass calibrated overrides."""
    preset = {
        "knobs": {
            "wobble_px": {"mean": 2.4, "std": 0.35, "min": 0.0, "max": 4.0},
            "paper_grain": {"mean": 0.45, "std": 0.1, "min": 0.0, "max": 1.0},
        },
        "color_stats": {
            "paper_rgb": {"mean": [0.92, 0.87, 0.77], "std": [0.02, 0.02, 0.02]},
            "ink_rgb": {"mean": [0.14, 0.11, 0.09], "std": [0.02, 0.02, 0.02]},
        },
    }
    cases = [
        {"name": "modern_tablet_stylus", "era": "20c_21c", "paper_rgb": (1.0, 1.0, 1.0)},
        {"name": "custom_dark", "era": "20c_21c", "substrate": "tablet_dark", "paper_rgb": (0.07, 0.07, 0.07)},
        {"name": "custom_stylus", "era": "20c_21c", "is_tablet_stylus": True, "paper_rgb": (0.95, 0.95, 0.93)},
    ]
    for st in cases:
        for seed in range(25):
            overrides, mode = sample_calibrated_style_overrides(
                st, preset, seed=seed, raw_anchor_prob=0.25
            )
            assert overrides == {}
            assert mode == "raw_broad_prior"


def test_cache_thread_safety_dir_scan_cache_and_paper_patch_all_preference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lock-guarded caches, directory scan mtime caching, and 'all' era preference."""
    assert hasattr(cal, "_CACHE_LOCK")

    # 1. Directory scan caching by (resolved_path, mtime_ns)
    patch_dir = tmp_path / "dir_bank"
    patch_dir.mkdir()
    Image.new("RGB", (32, 32), (240, 236, 225)).save(patch_dir / "a.png")
    Image.new("RGB", (32, 32), (235, 230, 218)).save(patch_dir / "b.png")

    rglob_calls = 0
    orig_rglob = Path.rglob

    def _counting_rglob(self: Path, pattern: str):
        nonlocal rglob_calls
        if self.resolve() == patch_dir.resolve():
            rglob_calls += 1
        return orig_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", _counting_rglob)
    with cal._CACHE_LOCK:
        cal._BANK_CACHE.clear()
        cal._PRESET_CACHE.clear()

    b1 = load_real_paper_bank(patch_dir)
    b2 = load_real_paper_bank(patch_dir)
    assert b1 is not None and len(b1) == 2
    assert b2 == b1
    assert rglob_calls == 1, f"Expected cached directory scan (1 rglob call), got {rglob_calls}"

    # 2. Thread-safe concurrent reads of preset & paper bank caches
    preset_p = tmp_path / "concurrent_preset.json"
    preset_p.write_text(json.dumps({"knobs": {"wobble_px": {"mean": 1.2, "std": 0.2}}}), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=6) as ex:
        p_futs = [ex.submit(load_calibrated_preset, preset_p) for _ in range(18)]
        b_futs = [ex.submit(load_real_paper_bank, patch_dir) for _ in range(18)]
        for f in p_futs:
            assert f.result()["knobs"]["wobble_px"]["mean"] == pytest.approx(1.2)
        for f in b_futs:
            assert len(f.result()) == 2

    # 3. sample_real_paper_patch prefers 'all' entries before arbitrary other eras
    bank = [
        {"array": np.full((16, 16, 3), 0.70, dtype=np.float32), "era": "<=18c", "patch_id": "p_18c"},
        {"array": np.full((16, 16, 3), 0.80, dtype=np.float32), "era": "19c", "patch_id": "p_19c"},
        {"array": np.full((16, 16, 3), 0.92, dtype=np.float32), "era": "all", "patch_id": "p_all"},
    ]
    for s in range(20):
        _, pid = sample_real_paper_patch(bank, era="20c_21c", seed=s)
        assert pid == "p_all"

    # When neither requested era nor 'all' exists, fall back to remaining entries
    bank_no_all = bank[:2]
    _, pid_fb = sample_real_paper_patch(bank_no_all, era="20c_21c", seed=0)
    assert pid_fb in {"p_18c", "p_19c"}
