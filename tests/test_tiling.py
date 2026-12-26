import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from tiling import blend_weight, map_scene, tile_starts  # noqa: E402


class PointwiseMapper:
    """Fake model with no spatial context: tiling must reproduce it exactly (up to uint8 rounding)."""

    def __init__(self):
        self.calls = 0

    def predict(self, s1, profile=None, mc_samples=20, threshold=0.5):
        self.calls += 1
        valid = np.isfinite(s1).all(0)
        prob = 1 / (1 + np.exp(-np.nan_to_num(s1[0] + 15) / 3))
        return SimpleNamespace(prob=prob.astype(np.float32), uncertainty=(0.5 * prob * valid).astype(np.float32),
                               valid=valid)


def _write(path, arr):
    from rasterio.transform import from_origin

    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=2,
                       dtype="float32", crs="EPSG:32633", transform=from_origin(0, 0, 10, 10)) as dst:
        dst.write(arr.astype(np.float32))


@pytest.mark.parametrize("n", [100, 512, 513, 1000, 1400])
def test_tile_starts_cover_with_overlap(n):
    s = tile_starts(n, 512, 64)
    assert s[0] == 0 and s[-1] + min(512, n) == n
    assert all(b - a <= 448 for a, b in zip(s, s[1:]))


def test_blend_weight_positive():
    w = blend_weight(512, 64)
    assert w.min() > 0 and w.max() == 1 and w[256, 256] == 1


@pytest.mark.parametrize("shape", [(1300, 900), (300, 700), (512, 512)])
def test_map_scene_matches_direct(tmp_path, shape):
    rng = np.random.default_rng(0)
    s1 = rng.normal(-15, 5, (2, *shape)).astype(np.float32)
    s1[:, :40, :60] = np.nan  # outside-swath corner
    _write(tmp_path / "scene.tif", s1)
    fm = PointwiseMapper()
    summ = map_scene(fm, tmp_path / "scene.tif", tmp_path / "out.tif", overlap=64, mc_samples=0, progress=False)
    with rasterio.open(tmp_path / "out.tif") as src:
        out = src.read()
    ref = fm.predict(s1)
    valid = ref.valid
    assert out.shape == (3, *shape)
    assert np.all(out[0][~valid] == 255)
    assert np.array_equal(out[0][valid], (ref.prob >= 0.5)[valid].astype(np.uint8))
    assert np.abs(out[1][valid].astype(int) - np.round(ref.prob * 100)[valid]).max() <= 1
    assert summ.height == shape[0] and summ.width == shape[1]
    assert np.isclose(summ.water_km2, ((ref.prob >= 0.5) & valid).sum() * 100 / 1e6)
