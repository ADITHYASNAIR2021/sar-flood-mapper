from pathlib import Path

import pytest

from floodkd.io import chip_id, event_of, load_splits

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "splits"


@pytest.mark.parametrize("name,expected", [
    ("USA_778194_LabelHand.tif", "USA_778194"),
    ("Sri-Lanka_249079_S1Hand.tif", "Sri-Lanka_249079"),
    ("Bolivia_103757_S2Hand.tif", "Bolivia_103757"),
    ("India_1000_S1OtsuLabelHand.tif", "India_1000"),
    ("Mekong_1149855_JRCWaterHand.tif", "Mekong_1149855"),
    ("Pakistan_43105_S1Weak.tif", "Pakistan_43105"),
    ("Ghana_1078550_S2IndexLabelWeak.tif", "Ghana_1078550"),
    (" USA_1_S1Hand.tif ", "USA_1"),
    ("readme.txt", None),
])
def test_chip_id(name, expected):
    assert chip_id(name) == expected


def test_event_of():
    assert event_of("Sri-Lanka_249079") == "Sri-Lanka"


def test_split_counts_fixture():
    """Official split CSVs (committed as fixtures) parse to 252/89/90/15 unique, disjoint ids."""
    if not FIX.exists():
        pytest.skip("split fixtures missing")
    s = load_splits(FIX)
    assert {k: len(v) for k, v in s.items()} == {"train": 252, "valid": 89, "test": 90, "bolivia": 15}
    all_ids = [c for v in s.values() for c in v]
    assert len(all_ids) == len(set(all_ids)) == 446
