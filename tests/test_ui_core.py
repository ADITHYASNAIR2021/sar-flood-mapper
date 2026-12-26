import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
pytest.importorskip("onnxruntime")
if not (APP / "model" / "student_int8.onnx").exists():
    pytest.skip("app model not packaged", allow_module_level=True)
sys.path.insert(0, str(APP))
from cases import CASES, GROUPS  # noqa: E402
from floodmap import FloodMapper, InputError, confidence_to_entropy, validate_and_read, validate_optical  # noqa: E402
from ui_core import analyse_chip, infer_chip, map_batch, render  # noqa: E402

FLOOD = APP / "samples" / "new_porto_alegre_2024_flood.tif"
NORMAL = APP / "samples" / "new_porto_alegre_2024_normal.tif"


@pytest.fixture(scope="module")
def fm():
    return FloodMapper(threads=2)


def _write(path: Path, arr: np.ndarray) -> Path:
    import rasterio

    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype.name) as dst:
        dst.write(arr)
    return path


def test_chip_with_change_and_live_redraw(fm):
    if not FLOOD.exists():
        pytest.skip("new-flood samples not packaged")
    scene = infer_chip(fm, str(FLOOD), str(NORMAL), mc=5)
    r = render(scene)
    assert r["overlay"].shape == (512, 512, 3) and {"Radar image", "Normal day", "Uncertainty"} <= set(r["views"])
    assert "In short" in r["md"] and "New flooding" in r["cards"]
    assert len(r["files"]) == 3 and all(Path(f).exists() for f in r["files"])
    rep = r["report"]
    assert rep["new_flood_km2"] <= rep["water_km2"] + 1e-9 and rep["confident_water_km2"] <= rep["water_km2"] + 1e-9
    # sliders redraw the stored scene: lower threshold = more water, higher confidence limit = more unsure area
    more = render(scene, thr=0.2, conf=0.95, files=False)["report"]
    assert more["water_km2"] >= rep["water_km2"] and more["unsure_pct"] >= rep["unsure_pct"]


def test_unsure_limit_is_a_confidence():
    assert confidence_to_entropy(0.5) == pytest.approx(1.0) and confidence_to_entropy(0.8) == pytest.approx(0.7219, abs=1e-3)
    assert confidence_to_entropy(0.8) * np.log(2) == pytest.approx(0.5, abs=1e-3)  # = 0.5 nats


def test_batch_keeps_duplicates_and_deletes_uploads(fm, tmp_path):
    if not FLOOD.exists():
        pytest.skip("new-flood samples not packaged")
    import zipfile

    for d in ("x", "y"):
        (tmp_path / d).mkdir()
        shutil.copy(FLOOD, tmp_path / d / "a.tif")
    bad = tmp_path / "bad.tif"
    bad.write_text("not a raster")
    paths = [tmp_path / "x" / "a.tif", tmp_path / "y" / "a.tif", bad]
    _, rows, z = map_batch(fm, [str(p) for p in paths], 0)
    assert [r[-1].split(":")[0] for r in rows] == ["ok", "ok", "skipped"]
    assert len([n for n in zipfile.ZipFile(z).namelist() if n.endswith(".tif")]) == 2
    assert not any(p.exists() for p in paths)


def test_bad_inputs_are_refused_with_a_reason(tmp_path):
    db = np.full((2, 512, 512), -12.0, np.float32)
    cases = {"linear power": 10 ** (db / 10), "2 bands": db[:1], "512x512": db[:, :256, :256],
             "float32": db.astype(np.int16), "no valid pixels": np.full_like(db, np.nan)}
    for i, (reason, arr) in enumerate(cases.items()):
        with pytest.raises(InputError, match=reason):
            validate_and_read(_write(tmp_path / f"{i}.tif", arr))
    txt = tmp_path / "a.txt"
    txt.write_text("x")
    with pytest.raises(InputError, match="GeoTIFF"):
        validate_and_read(txt)


def test_cases_catalogue_and_expert_label(fm):
    assert len({c.file for c in CASES}) == len(CASES) and {c.kind for c in CASES} == {g[0] for g in GROUPS}
    live = [c for c in CASES if c.path.exists()]
    if not live:
        pytest.skip("samples not packaged")
    for c in live:  # every flood case has its normal-day image, every benchmark case its expert label
        assert (c.kind != "flood" or c.before is not None) and (c.kind != "benchmark" or c.label is not None)
    bench = next((c for c in live if c.label is not None), None)
    if bench is None:
        pytest.skip("labels not packaged")
    r = analyse_chip(fm, str(bench.path), None, bench.file, str(bench.label), mc=0, files=False)
    assert 0.0 <= r["report"]["expert_iou"] <= 1.0 and r["views"]["Experts' map"].shape == (512, 512, 3)
    assert "Match with experts" in r["cards"] and bench.path.exists()  # bundled samples are never deleted


def _photo(clear_rows: int = 512, rest: int = 9) -> np.ndarray:
    a = np.full((7, 512, 512), 800, np.uint16)
    a[6] = 4
    a[6, clear_rows:] = rest  # Sentinel-2 class: 9 = cloud, 11 = snow
    return a


def test_photo_is_used_only_where_it_is_clear(fm, tmp_path):
    if fm.opt is None:
        pytest.skip("photo model not packaged")
    rng = np.random.default_rng(0)
    s1 = np.stack([rng.normal(-10, 2, (512, 512)), rng.normal(-17, 2, (512, 512))]).astype(np.float32)
    radar = _write(tmp_path / "r.tif", s1)
    alone = infer_chip(fm, str(radar), mc=0)["res"]
    half = infer_chip(fm, str(radar), mc=0, optical=str(_write(tmp_path / "o.tif", _photo(200))))
    assert half["res"].optical[:200].all() and not half["res"].optical[200:].any()
    assert np.array_equal(half["res"].prob[200:], alone.prob[200:])  # under cloud: exactly the radar answer
    assert not np.array_equal(half["res"].prob[:200], alone.prob[:200])
    snow = infer_chip(fm, str(radar), mc=0, optical=str(_write(tmp_path / "s.tif", _photo(200, rest=11))))
    assert np.array_equal(snow["res"].prob, half["res"].prob)  # snow is treated like cloud (docs/DEVIATIONS.md D47)
    r = render(half, files=False)
    assert r["report"]["optical_used_pct"] == pytest.approx(100 * 200 / 512) and "Satellite photo" in r["views"]
    cloudy = infer_chip(fm, str(radar), mc=0, optical=str(_write(tmp_path / "c.tif", _photo(0))))
    assert np.array_equal(cloudy["res"].prob, alone.prob) and any("radar only" in w for w in cloudy["warnings"])


def test_bad_photos_are_refused_with_a_reason(tmp_path):
    good, scl, dark = _photo(), _photo(), _photo()
    scl[6] = 300
    dark[:6] = 0
    cases = {"7 bands": good[:6], "512x512": good[:, :100, :100], "SCL": scl, "digital numbers": dark}
    for i, (reason, arr) in enumerate(cases.items()):
        with pytest.raises(InputError, match=reason):
            validate_optical(_write(tmp_path / f"{i}.tif", arr))
