"""CPU-only unit tests for the hw-score-sim Sim2Real POC data & macro-tuning scripts.

Covers:
1. ``scripts/build_invbin_pairs.py``:
   - Exact (real_rgb.png, stroke_mask.png, sdf.png) shapes and ink/SDF alignment
   - Strict era stratification (<=18c <= 40%, 19c >= 20%, 20c_21c >= 40%)
   - Source-balanced fallback when era metadata is predominantly unknown
   - Blank / low-contrast crop rejection
2. ``scripts/cmaes_tune_hwsim.py``:
   - Feature extraction (32D), RBF MMD^2, Polynomial KID, Patch-16 classifier AUC
   - Fast 3-iteration CMA-ES smoke test verifying MMD decreases and variance floor is preserved
   - Live `hw-score-sim` `render_sim_crops_for_knobs` integration smoke test
"""

from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# Hard CPU-only guard
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_invbin_pairs as invbin
import cmaes_tune_hwsim as tuner


# ---------------------------------------------------------------------------
# Helpers to synthesize realistic mock manuscript pages on CPU
# ---------------------------------------------------------------------------


def _make_mock_hw_page(
    width: int = 320,
    height: int = 320,
    seed: int = 0,
    blank: bool = False,
    stroke_thickness: int = 2,
    ink_level: float = 0.18,
    paper_grain: float = 0.03,
) -> np.ndarray:
    """Create a synthetic RGB manuscript page (uint8) with staves & noteheads."""
    rng = np.random.default_rng(int(seed))
    base_rgb = np.array([235.0, 226.0, 206.0], dtype=np.float32)
    noise = rng.normal(0.0, paper_grain * 255.0, size=(height, width, 3)).astype(np.float32)
    img = np.clip(base_rgb[None, None, :] + noise, 0.0, 255.0)

    if not blank:
        ink_rgb = np.array([ink_level * 255.0, ink_level * 220.0, ink_level * 190.0], dtype=np.float32)
        t = max(1, int(stroke_thickness))
        # Draw multiple 5-line staves across the page.
        for sys_y in range(28, height - 32, 64):
            for li in range(5):
                y = sys_y + li * 8
                if 0 <= y < height - t:
                    img[y : y + t, 12 : width - 12, :] = ink_rgb
            # Draw noteheads and stems along the staff.
            for nx in range(24, width - 20, 22):
                ny = sys_y + int(rng.integers(0, 32))
                r_y = max(3, t + 2)
                r_x = max(4, t + 3)
                yy, xx = np.ogrid[:height, :width]
                ellipse = ((yy - ny) / float(r_y)) ** 2 + ((xx - nx) / float(r_x)) ** 2 <= 1.0
                img[ellipse] = ink_rgb
                # Stem
                stem_h = 22
                y0 = max(0, ny - stem_h)
                img[y0:ny, nx + r_x - 1 : min(width, nx + r_x - 1 + t), :] = ink_rgb

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tests for build_invbin_pairs.py
# ---------------------------------------------------------------------------


def test_invbin_mask_and_sdf_alignment(tmp_path: Path) -> None:
    """Synthetic mock real-HW image -> exact mask & SDF shapes, alignment, and manifest fields."""
    img_path = tmp_path / "mock_page.png"
    arr = _make_mock_hw_page(width=300, height=300, seed=7, blank=False)
    Image.fromarray(arr, mode="RGB").save(img_path)

    manifest_in = tmp_path / "in.jsonl"
    manifest_in.write_text(
        json.dumps({"image_path": str(img_path), "era": "19c", "source": "mock_src", "page_id": "p0"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_pairs"
    summary = invbin.build_invbin_dataset(
        manifest_path=manifest_in,
        out_dir=out_dir,
        max_pages=5,
        crops_per_page=2,
        crop_size=128,
        seed=42,
        workers=2,
    )

    assert summary["output_crops"] >= 1
    assert summary["stats"]["pages_ok"] == 1

    manifest_out = out_dir / "manifest.jsonl"
    assert manifest_out.exists()
    rows = [json.loads(line) for line in manifest_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == summary["output_crops"]

    rec = rows[0]
    for key in ("era", "source", "ink_density", "path", "real_rgb_path", "stroke_mask_path", "sdf_path"):
        assert key in rec
    assert rec["era"] == "19c"
    assert rec["source"] == "mock_src"
    assert 0.025 <= rec["ink_density"] <= 0.48

    rgb = np.asarray(Image.open(rec["real_rgb_path"]))
    mask = np.asarray(Image.open(rec["stroke_mask_path"]))
    sdf = np.asarray(Image.open(rec["sdf_path"]))

    assert rgb.shape == (128, 128, 3)
    assert mask.shape == (128, 128)
    assert sdf.shape == (128, 128)

    # Inside ink pixels (mask > 200), SDF must be < 128; far paper (mask == 0) must have mean SDF > 128.
    ink_pixels = mask > 200
    bg_pixels = mask == 0
    assert ink_pixels.any() and bg_pixels.any()
    assert float(sdf[ink_pixels].mean()) < 128.0
    assert float(sdf[bg_pixels].mean()) > 128.0


def test_invbin_blank_crop_rejection(tmp_path: Path) -> None:
    """Blank / low-contrast pages must be rejected with zero saved crops."""
    blank_path = tmp_path / "blank.png"
    arr = _make_mock_hw_page(width=256, height=256, seed=11, blank=True, paper_grain=0.01)
    Image.fromarray(arr, mode="RGB").save(blank_path)

    manifest_in = tmp_path / "blank.jsonl"
    manifest_in.write_text(
        json.dumps({"image_path": str(blank_path), "era": "20c_21c", "source": "mock_blank", "page_id": "b0"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_blank"
    summary = invbin.build_invbin_dataset(
        manifest_path=manifest_in,
        out_dir=out_dir,
        max_pages=5,
        crops_per_page=3,
        crop_size=128,
        seed=42,
        workers=1,
    )
    assert summary["output_crops"] == 0
    assert summary["stats"]["pages_skipped"] == 1
    assert summary["stats"]["crops_rejected"] > 0


def test_invbin_strict_era_stratification_and_source_fallback() -> None:
    """Verify <=18c <= 40%, 19c >= 20%, 20c_21c >= 40% when era metadata is present, and source balance fallback."""
    # Case 1: Rich era metadata -> strict quotas must hold.
    rows = []
    for i in range(60):
        rows.append({"_era": "le_18c", "_source": f"s_old_{i % 2}", "page_id": f"old_{i}"})
    for i in range(40):
        rows.append({"_era": "19c", "_source": f"s_19_{i % 3}", "page_id": f"c19_{i}"})
    for i in range(60):
        rows.append({"_era": "20c_21c", "_source": f"s_mod_{i % 4}", "page_id": f"mod_{i}"})

    sel, strat = invbin.select_stratified_pages(rows, max_pages=50, seed=123)
    assert strat == "strict_era_stratified"
    assert len(sel) == 50
    counts = collections.Counter(r["_era"] for r in sel)
    assert counts["le_18c"] / 50.0 <= 0.40 + 1e-9
    assert counts["19c"] / 50.0 >= 0.20 - 1e-9
    assert counts["20c_21c"] / 50.0 >= 0.40 - 1e-9

    # Case 2: Mostly unknown eras -> source-balanced fallback.
    unk_rows = []
    for src_idx in range(4):
        for i in range(25):
            unk_rows.append({"_era": "unknown", "_source": f"archive_{src_idx}", "page_id": f"u_{src_idx}_{i}"})
    sel2, strat2 = invbin.select_stratified_pages(unk_rows, max_pages=20, seed=123)
    assert strat2 == "source_balanced_fallback"
    assert len(sel2) == 20
    src_counts = collections.Counter(r["_source"] for r in sel2)
    # Every source should get exactly 5 pages in round-robin balance.
    assert set(src_counts.values()) == {5}


# ---------------------------------------------------------------------------
# Tests for cmaes_tune_hwsim.py
# ---------------------------------------------------------------------------


def test_cmaes_smoke_mmd_decreases_and_variance_floor_preserved(tmp_path: Path) -> None:
    """Fast 3-iteration CMA-ES smoke test verifying MMD decreases & hard std floor holds."""
    # Target "real" crops: thick dark strokes + mild paper grain.
    real_crops = [
        _make_mock_hw_page(
            width=128,
            height=128,
            seed=200 + i,
            stroke_thickness=3,
            ink_level=0.10,
            paper_grain=0.055,
        ).mean(axis=2) / 255.0
        for i in range(8)
    ]

    knobs = ("stroke_scale", "ink_dropout", "paper_grain")
    min_std_frac = 0.10

    def _fast_sim_generator(
        specs: Dict[str, Dict[str, float]],
        codec: tuner.KnobDistributionCodec,
        eval_seed: int,
    ) -> List[np.ndarray]:
        rng = np.random.default_rng(int(eval_seed))
        crops: List[np.ndarray] = []
        for i in range(6):
            ov = codec.sample_style_overrides(specs, rng)
            # Map continuous macro knobs directly to stroke thickness, ink darkness, and paper grain.
            thick = max(1, int(round(1.0 + 1.8 * ov["stroke_scale"])))
            ink_lvl = float(np.clip(0.05 + 0.65 * ov["ink_dropout"], 0.04, 0.55))
            p_grain = float(np.clip(ov["paper_grain"] * 0.5, 0.005, 0.12))
            rgb = _make_mock_hw_page(
                width=128,
                height=128,
                seed=eval_seed + i * 31,
                stroke_thickness=thick,
                ink_level=ink_lvl,
                paper_grain=p_grain,
            )
            crops.append((rgb.mean(axis=2) / 255.0).astype(np.float32))
        return crops

    out_preset = tmp_path / "calibrated_preset.json"
    preset = tuner.tune_macro_knobs(
        real_crops=real_crops,
        knob_names=knobs,
        era="19c",
        iterations=3,
        pop_size=6,
        samples_per_eval=6,
        min_std_frac=min_std_frac,
        max_std_frac=0.35,
        seed=42,
        sim_crop_generator=_fast_sim_generator,
        out_preset=out_preset,
    )

    assert out_preset.exists()
    loaded = json.loads(out_preset.read_text(encoding="utf-8"))
    assert len(loaded["history"]) == 3
    assert loaded["era"] == "19c"

    # MMD^2 must decrease (or strictly improve) after optimization.
    mmd_before = loaded["metrics_before"]["mmd2"]
    mmd_after = loaded["metrics_after"]["mmd2"]
    assert mmd_after < mmd_before, f"Expected MMD^2 to decrease, got before={mmd_before}, after={mmd_after}"

    # Patch-16 AUC must be logged before & after in [0, 1].
    assert 0.0 <= loaded["metrics_before"]["patch16_auc"] <= 1.0
    assert 0.0 <= loaded["metrics_after"]["patch16_auc"] <= 1.0

    # Explicit variance floor must be strictly preserved for every tuned knob.
    for k in knobs:
        spec = loaded["knobs"][k]
        span = spec["max"] - spec["min"]
        assert spec["std"] >= min_std_frac * span - 1e-6, f"Knob {k} violated variance floor: {spec}"
        assert spec["min"] <= spec["mean"] <= spec["max"]


def test_cmaes_live_hwsim_render_integration() -> None:
    """Verify live hw-score-sim rendering + 32D feature extraction works end-to-end on CPU."""
    codec = tuner.KnobDistributionCodec(knob_names=("stroke_scale", "wobble_px", "paper_grain"))
    specs = codec.decode(codec.default_vector())
    crops = tuner.render_sim_crops_for_knobs(
        specs,
        codec,
        n_samples=2,
        crop_size=128,
        page_w=512,
        page_h=640,
        seed=77,
        workers=2,
    )
    assert len(crops) == 2
    for c in crops:
        assert c.shape == (128, 128)
        feat = tuner.extract_crop_features(c)
        assert feat.shape == (32,)
        assert np.all(np.isfinite(feat))
