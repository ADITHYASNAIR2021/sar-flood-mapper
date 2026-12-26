import numpy as np

from floodkd.transforms import apply_geom, augment_sample, build_channels

STATS = {k: {"p1": -30.0, "p99": 5.0, "mean": -10.0, "std": 5.0} for k in ("VV", "VH", "VV-VH")}


def test_augment_identical_on_all_arrays():
    rng = np.random.default_rng(0)
    base = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    for _ in range(20):
        s = {"x": np.stack([base, base * 2, base * 3]), "y": base.astype(np.int64), "p_t": base / 10, "w": base + 1}
        out = augment_sample(s, rng, crop_size=32)
        ref = out["y"].astype(np.float32)
        assert out["x"].shape == (3, 32, 32)
        np.testing.assert_array_equal(out["x"][0], ref)
        np.testing.assert_array_equal(out["x"][1], ref * 2)
        np.testing.assert_allclose(out["p_t"], ref / 10)
        np.testing.assert_array_equal(out["w"], ref + 1)


def test_apply_geom_known_pattern():
    a = np.array([[1, 2], [3, 4]])
    np.testing.assert_array_equal(apply_geom(a, True, False, 0), [[2, 1], [4, 3]])
    np.testing.assert_array_equal(apply_geom(a, False, True, 0), [[3, 4], [1, 2]])
    np.testing.assert_array_equal(apply_geom(a, False, False, 1), [[2, 4], [1, 3]])


def test_nan_to_zero_and_invalid():
    s1 = np.full((2, 4, 4), -10.0, dtype=np.float32)
    s1[0, 1, 1] = np.nan
    s1[1, 2, 3] = np.nan
    x, finite = build_channels(s1, STATS, f1=True)
    assert np.isfinite(x).all()
    assert not finite[1, 1] and not finite[2, 3]
    assert finite.sum() == 14
    assert (x[:, 1, 1] == 0).all()


def test_f1_off_zero_third_channel_and_jitter_preserves_ratio():
    s1 = np.random.default_rng(0).uniform(-25, -5, (2, 8, 8)).astype(np.float32)
    x_off, _ = build_channels(s1, STATS, f1=False)
    assert (x_off[2] == 0).all()
    x_a, _ = build_channels(s1, STATS, f1=True, jitter_db=0.0)
    x_b, _ = build_channels(s1, STATS, f1=True, jitter_db=0.7)
    np.testing.assert_allclose(x_a[2], x_b[2], atol=1e-6)  # VV-VH unchanged by common offset
    assert not np.allclose(x_a[0], x_b[0])
