"""v0.9 realism: compact dense archival layouts, bold scan-ink profile, Tier 2/3 probe helpers."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from hw_score_sim import realism_bench_t2 as t2
from hw_score_sim.profile_resolver import (
    ALL_ARCHIVAL_LAYOUT_PROFILES,
    ARCHIVAL_LAYOUT_PROFILES,
    COMPACT_ARCHIVAL_LAYOUT_PROFILES,
    apply_dense_archival_profile,
    apply_scan_ink_profile,
)
from hw_score_sim.sampler import ScribeSampler


def test_compact_profiles_registered_and_fill_page():
    for name in ("compact_12", "compact_14", "compact_16", "compact_18", "compact_oblong_12"):
        assert name in COMPACT_ARCHIVAL_LAYOUT_PROFILES and name in ALL_ARCHIVAL_LAYOUT_PROFILES
        assert name not in ARCHIVAL_LAYOUT_PROFILES  # default deterministic picks stay unchanged
        st = apply_dense_archival_profile({"name": "x", "era": "classical"}, layout_profile=name)
        assert st["dense_archival_fill_page"] is True
        assert 11 <= st["target_staves_per_page"] <= 18
        assert st["dense_archival_sp_divisor"] >= 7.8
    st = apply_dense_archival_profile({"name": "x"}, layout_profile="oblong_10")
    assert st["dense_archival_fill_page"] is False


def test_scan_ink_profile_is_bold_pure_and_idempotent():
    base = {
        "name": "s",
        "era": "classical",
        "ink_rgb": (0.30, 0.25, 0.20),
        "staff_ink_rgb": (0.55, 0.50, 0.45),
        "stroke_scale": 0.8,
        "bleed_through": 0.28,
        "verso_bleed_alpha": 0.2,
        "stain_prob": 0.5,
        "rastrum_wobble": 1.8,
    }
    snapshot = dict(base)
    out = apply_scan_ink_profile(base, bold=0.8)
    assert base == snapshot  # not mutated
    assert max(out["ink_rgb"]) < max(base["ink_rgb"])
    assert out["stroke_scale"] > base["stroke_scale"]
    assert out["bleed_through"] == 0.0
    assert out["verso_bleed_alpha"] is None
    assert out["stain_prob"] <= 0.04
    assert out["rastrum_wobble"] <= 0.45
    assert out["staff_line_weight_profile"] == "uniform"
    again = apply_scan_ink_profile(out, bold=0.8)
    assert again["ink_rgb"] == out["ink_rgb"]
    assert again["stroke_scale"] >= out["stroke_scale"]


def test_sampler_scan_ink_flag_default_off_and_on():
    off, _ = ScribeSampler("wild_archive", master_seed=7, archival_layout="compact_14").sample("a", 0)
    on, _ = ScribeSampler("wild_archive", master_seed=7, archival_layout="compact_14", scan_ink=True).sample("a", 0)
    assert "scan_ink_profile" not in off
    assert on["scan_ink_profile"] is not None
    assert on["bleed_through"] == 0.0
    assert max(on["ink_rgb"]) <= 0.28
    assert on["ink_rgb"][0] > on["ink_rgb"][1] > on["ink_rgb"][2]


def _synthetic_page(w: int = 700, h: int = 1000) -> Image.Image:
    arr = np.full((h, w), 235, dtype=np.uint8)
    for staff in range(12):
        y0 = 60 + staff * 75
        for line in range(5):
            arr[y0 + line * 7 : y0 + line * 7 + 1, 40 : w - 40] = 40
    return Image.fromarray(arr, mode="L").convert("RGB")


def test_sample_system_strips_shape_and_determinism():
    page = _synthetic_page()
    a, st = t2.sample_system_strips(page, num_strips=4, seed=3)
    b, _ = t2.sample_system_strips(page, num_strips=4, seed=3)
    assert len(a) == 4
    assert all(s.size == (t2.STRIP_W, t2.STRIP_H) for s in a)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    assert st["scale_factor"] > 0 and isinstance(st["sp_missing"], bool)


def test_sample_system_strips_tiny_and_blank_pages():
    for img in (Image.new("RGB", (90, 60), (240, 240, 240)), Image.new("RGB", (1024, 300), (255, 255, 255))):
        strips, _ = t2.sample_system_strips(img, num_strips=3, seed=1)
        assert len(strips) == 3
        assert all(s.size == (t2.STRIP_W, t2.STRIP_H) for s in strips)


def test_gpu_allowed_respects_lock(tmp_path):
    lock = tmp_path / "LOCK"
    lock.write_text("x")
    assert t2.gpu_allowed(lock_path=lock) is False
    assert t2.resolve_device("cpu") == "cpu"


def test_cross_archive_groups_merge_rare_and_bucket_sim(tmp_path):
    imgs = tmp_path / "images"
    imgs.mkdir()
    rows = []
    paths = []
    for i in range(7):
        lib = "D-A" if i < 4 else ("D-B" if i < 6 else "D-C")
        rows.append('{"id": "r_%d", "library": "%s"}' % (i, lib))
        paths.append(imgs / f"r_{i}.jpg")
    (tmp_path / "manifest.jsonl").write_text("\n".join(rows), encoding="utf-8")
    real_g, sim_g, diag = t2.cross_archive_groups(paths, [f"s{i}" for i in range(20)], n_buckets=5)
    assert diag["library_resolved_frac"] == 1.0
    assert real_g[:4] == ["real:D-A"] * 4
    assert set(real_g[4:]) == {"real:rare"}  # libraries with <3 pages merged
    assert set(sim_g) <= {f"sim:{k}" for k in range(5)}
    assert sim_g == t2.cross_archive_groups(paths, [f"s{i}" for i in range(20)], n_buckets=5)[1]


@pytest.mark.parametrize("backbone", ["convnext"])
def test_make_embed_fn_returns_fixed_vector(backbone):
    pytest.importorskip("timm")
    try:
        fn, meta = t2.make_frozen_embed_fn(backbone, device="cpu")
    except Exception as exc:  # weights not cached / offline
        pytest.skip(f"backbone unavailable: {exc}")
    v1 = fn(_synthetic_page(300, 400))
    v2 = fn(_synthetic_page(400, 300))
    assert v1.ndim == 1 and v1.shape == v2.shape and np.isfinite(v1).all()
    assert meta["resolved"].startswith("convnext") and meta["fallback_used"] is False


def test_graded_metrics_and_mmd_behaviour():
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 100)
    z = np.concatenate([rng.normal(0, 1, 100), rng.normal(4, 1, 100)])
    g = t2.graded_metrics(y, z)
    assert g["dprime"] > 3 and g["tpr_at_fpr_05"] > 0.9
    a = rng.normal(size=(60, 40))
    same = t2.unbiased_mmd2_poly(a[:30], a[30:])
    shifted = t2.unbiased_mmd2_poly(a[:30], a[30:] + 1.5)
    assert shifted > same


def test_gpu_lock_guard_aborts_factory(tmp_path):
    lock = tmp_path / "L"
    f = t2._guard_factory(lambda: object(), "cuda", lock_path=lock)
    assert f() is not None
    lock.write_text("x")
    with pytest.raises(t2.GpuLockAppeared):
        f()
    assert t2._guard_factory(lambda: 1, "cpu", lock_path=lock)() == 1


def test_split_archives_balanced_keeps_archives_whole():
    g = ["a"] * 10 + ["b"] * 8 + ["c"] * 5 + ["d"] * 4
    side = t2.split_archives_balanced(g)
    for arch in set(g):
        assert len({s for s, x in zip(side, g) if x == arch}) == 1
    assert set(side) == {0, 1}
