"""B4 Verification: opt-in non_periodic_tile=True eliminates 256-px periodic autocorrelation in StrokeCanvas."""
from __future__ import annotations

import numpy as np
import pytest

from hw_score_sim.stroke_engine import StrokeCanvas


def _autocorr_2d(field: np.ndarray) -> np.ndarray:
    x = field.astype(np.float64) - float(np.mean(field))
    f = np.fft.rfft2(x)
    ac = np.fft.irfft2(np.abs(f) ** 2, s=x.shape)
    return ac / max(float(ac[0, 0]), 1e-12)


def test_default_periodic_tile_preserved_for_v01019_determinism() -> None:
    """Default non_periodic_tile=False preserves exact v0.10.19 tiling & determinism."""
    c1 = StrokeCanvas(512, 512, (0.95, 0.93, 0.89), rng=np.random.default_rng(101))
    c2 = StrokeCanvas(512, 512, (0.95, 0.93, 0.89), rng=np.random.default_rng(101), non_periodic_tile=False)
    t1 = c1.get_tooth_patch(0, 0, 512, 512)
    t2 = c2.get_tooth_patch(0, 0, 512, 512)
    np.testing.assert_array_equal(t1, t2)
    # Periodic 256x256 tile matches across adjacent 256px blocks when non_periodic_tile=False
    np.testing.assert_array_equal(t1[:256, :256], t1[:256, 256:512])
    np.testing.assert_array_equal(t1[:256, :256], t1[256:512, :256])


@pytest.mark.parametrize("seed", [42, 777, 2026])
def test_non_periodic_tile_zero_256px_autocorrelation_tooth_and_pooling(seed: int) -> None:
    """non_periodic_tile=True eliminates 256-px periodic autocorrelation on 1536x1024 for tooth & pooling."""
    w, h = 1024, 1536
    c_np = StrokeCanvas(w, h, (0.94, 0.91, 0.85), rng=np.random.default_rng(seed), non_periodic_tile=True)
    tooth = c_np.get_tooth_patch(0, 0, w, h)
    pool = c_np.get_pooling_patch(0, 0, w, h)

    assert tooth.shape == (h, w)
    assert tooth.dtype == np.float32
    assert float(tooth.min()) >= 0.0 and float(tooth.max()) <= 1.0

    assert pool.shape == (h, w)
    assert pool.dtype == np.float32
    assert float(pool.min()) >= -1.0 and float(pool.max()) <= 1.0

    ac_t = _autocorr_2d(tooth)
    ac_p = _autocorr_2d(pool)

    # Periodic tiling has ac == 1.0 at (256, 0), (0, 256), (256, 256); non-periodic must be near 0!
    for name, ac in (("tooth", ac_t), ("pooling", ac_p)):
        assert abs(float(ac[256, 0])) < 0.06, f"{name} 256px Y-lag peak: {ac[256, 0]:.4f}"
        assert abs(float(ac[0, 256])) < 0.06, f"{name} 256px X-lag peak: {ac[0, 256]:.4f}"
        assert abs(float(ac[256, 256])) < 0.06, f"{name} 256px diag peak: {ac[256, 256]:.4f}"
        assert abs(float(ac[512, 0])) < 0.06, f"{name} 512px Y-lag peak: {ac[512, 0]:.4f}"
        assert abs(float(ac[0, 512])) < 0.06, f"{name} 512px X-lag peak: {ac[0, 512]:.4f}"


def test_non_periodic_tile_is_deterministic_for_fixed_seed() -> None:
    c1 = StrokeCanvas(640, 512, (0.95, 0.93, 0.89), rng=np.random.default_rng(55), non_periodic_tile=True)
    c2 = StrokeCanvas(640, 512, (0.95, 0.93, 0.89), rng=np.random.default_rng(55), non_periodic_tile=True)
    np.testing.assert_array_equal(c1.get_tooth_patch(0, 0, 640, 512), c2.get_tooth_patch(0, 0, 640, 512))
    np.testing.assert_array_equal(c1.get_pooling_patch(0, 0, 640, 512), c2.get_pooling_patch(0, 0, 640, 512))
