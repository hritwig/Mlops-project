from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from messwaste.data_checks import (
    check_duplicate_rows,
    check_leaking_column,
    check_sentinel_value,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
    normalise_level,
    public_view,
)

NUMERIC = ["students_registered", "attendance_pct", "menu_rating", "temp_c", "cooked_kg", "plate_size_cm"]


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        hostel = ["Boys Hostel 1", "Boys Hostel 2", "Girls Hostel"][i % 3]
        cooked = float(rng.uniform(200, 600))
        if hostel == "Boys Hostel 1":
            cooked *= 1000  # the historical grams mix-up
        rows.append(
            {
                "record_id": f"R{i:03d}",
                "date": str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 2)),
                "students_registered": int(rng.integers(300, 1200)),
                "attendance_pct": 93 if 5 <= i < 20 else int(rng.integers(40, 92)),
                "menu_rating": round(float(rng.uniform(1, 5)), 1),
                "temp_c": round(float(rng.uniform(10, 40)), 1),
                "cooked_kg": cooked,
                "plate_size_cm": round(float(rng.uniform(22, 32)), 1),
                "meal": ["dinner", "DINNER", " dinner ", "din."][i % 4],
                "hostel": hostel,
                "waste_kg": float(rng.uniform(25, 45)),
            }
        )
    return pd.DataFrame(rows)


def test_unit_mixup_found(frame):
    found = check_unit_mixup(frame, "hostel", NUMERIC)
    assert found["present"] is True
    assert found["column"] == "cooked_kg"
    assert found["group_value"] == "Boys Hostel 1"
    assert found["factor"] == 1000.0


def test_duplicates_counted(frame):
    doubled = pd.concat([frame, frame.head(3)], ignore_index=True)
    assert check_duplicate_rows(doubled) == {"present": True, "count": 3}
    assert check_duplicate_rows(frame) == {"present": False, "count": 0}


def test_stuck_sensor_window(frame):
    found = check_stuck_sensor(frame, "date", NUMERIC)
    assert found["present"] is True
    assert found["column"] == "attendance_pct"
    assert found["start_date"] < found["end_date"]


def test_sentinel_value_found(frame):
    dirty = frame.copy()
    dirty.loc[dirty.index[:7], "temp_c"] = -999.0
    found = check_sentinel_value(dirty, NUMERIC)
    assert found["present"] is True
    assert found["value"] == -999.0
    assert found["count"] == 7


def test_no_sentinel_in_clean_frame(frame):
    assert check_sentinel_value(frame, NUMERIC)["present"] is False


def test_target_typos_detected():
    y = np.concatenate([np.linspace(20, 45, 197), np.array([380.0, 400.0, 410.0])])
    table = pd.DataFrame({"waste_kg": y})
    found = check_target_typos(table, "waste_kg")
    assert found["present"] is True
    assert found["count"] == 3


def test_target_typos_absent_on_clean_target(frame):
    assert check_target_typos(frame, "waste_kg")["present"] is False


def test_spelling_variants_meal(frame):
    later = pd.DataFrame({"meal": ["breakfast", "lunch", "dinner"]})
    found = check_spelling_variants(frame, later, ["meal", "hostel"])
    assert found["present"] is True
    assert found["column"] == "meal"
    assert found["true_levels"] == 3


def test_normalise_level():
    for raw in [" Dinner", "DINNER ", "din.", "dinner"]:
        assert normalise_level(raw) == "dinner"


def test_leaking_column_absent_when_holdout_has_every_field(frame):
    holdout = frame.drop(columns=["waste_kg"])
    assert check_leaking_column(frame, holdout, "waste_kg")["present"] is False


def test_leaking_column_found_when_a_column_vanishes(frame):
    frame = frame.copy()
    frame["waste_after_cleanup_kg"] = frame["waste_kg"] * 1.0
    holdout = frame.drop(columns=["waste_kg", "waste_after_cleanup_kg"])
    found = check_leaking_column(frame, holdout, "waste_kg")
    assert found["present"] is True
    assert found["column"] == "waste_after_cleanup_kg"


def test_public_view_drops_private_keys(frame):
    later = pd.DataFrame({"meal": ["lunch"]})
    block = {"spelling_variants": check_spelling_variants(frame, later, ["meal"])}
    assert all(not k.startswith("_") for k in public_view(block)["spelling_variants"])
