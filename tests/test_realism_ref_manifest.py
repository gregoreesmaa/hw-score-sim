"""Tests for --real-ref-manifest support in hw_score_sim.realism_bench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw_score_sim.realism_bench import (
    _build_arg_parser,
    _load_manifest_image_paths,
)


def _make_dummy_image(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(160, 240, size=(64, 64, 3), dtype=np.uint8)
    arr[20:22, 8:56] = 30
    arr[28:30, 8:56] = 30
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=90)


def test_load_manifest_stratified_and_groups(tmp_path: Path) -> None:
    imgs_a = [tmp_path / "arch_a" / f"a_{i}.jpg" for i in range(6)]
    imgs_b = [tmp_path / "arch_b" / f"b_{i}.jpg" for i in range(6)]
    for i, p in enumerate(imgs_a):
        _make_dummy_image(p, seed=10 + i)
    for i, p in enumerate(imgs_b):
        _make_dummy_image(p, seed=100 + i)

    manifest = tmp_path / "pool.jsonl"
    rows = []
    for i, p in enumerate(imgs_a):
        rows.append({"image": str(p), "archive": "rism_hw", "group": f"rism_{i // 2}"})
    for i, p in enumerate(imgs_b):
        # Use relative path for archive B to verify relative path resolution
        rel = p.relative_to(tmp_path).as_posix()
        rows.append({"image": rel, "archive": "debussy", "work_id": f"deb_{i // 2}"})
    # Also include a missing path to confirm it is skipped cleanly
    rows.append({"image": str(tmp_path / "missing.jpg"), "archive": "ghost"})
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    paths, grp_overrides = _load_manifest_image_paths(manifest, max_pages=6, seed=42)
    assert len(paths) == 6
    # Stratified sampling should pick 3 from arch_a and 3 from arch_b
    n_a = sum(1 for p in paths if p.parent.name == "arch_a")
    n_b = sum(1 for p in paths if p.parent.name == "arch_b")
    assert n_a == 3 and n_b == 3
    assert all(p in grp_overrides for p in paths)
    assert all(grp_overrides[p].startswith("real:") for p in paths)

    # Determinism check
    paths2, grp2 = _load_manifest_image_paths(manifest, max_pages=6, seed=42)
    assert paths2 == paths
    assert grp2 == grp_overrides


def test_load_manifest_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_manifest_image_paths(tmp_path / "nonexistent.jsonl", max_pages=10, seed=0)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        _load_manifest_image_paths(empty, max_pages=10, seed=0)


def test_cli_accepts_real_ref_manifest_without_real_dir() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(
        [
            "--real-ref-manifest",
            "pool.jsonl",
            "--sim-dir",
            "sim",
            "--out-dir",
            "out",
        ]
    )
    assert args.real_ref_manifest == "pool.jsonl"
    assert args.real_dir is None
    # Legacy --real-dir still works identically
    args_legacy = parser.parse_args(
        [
            "--real-dir",
            "real",
            "--sim-dir",
            "sim",
            "--out-dir",
            "out",
        ]
    )
    assert args_legacy.real_dir == "real"
    assert args_legacy.real_ref_manifest is None
