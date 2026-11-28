from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def params() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def tiny_train() -> pd.DataFrame:
    """Eight rows shaped exactly like train.csv, including the real traps."""
    rows = [
        # record, date, students, att, rating, temp, cooked, plate, meal, hostel, waste
        ("R1", "2026-01-01", 800, 70, 3.0, 20.0, 400.0, 27.0, "dinner", "Girls Hostel", 30.0),
        ("R2", "2026-01-02", 900, 80, 4.0, 22.0, 450.0, 28.0, " Lunch", "Boys Hostel 2", 35.0),
        ("R3", "2026-01-03", 700, 60, 2.0, 25.0, 300.0, 26.0, "bre.", "Boys Hostel 1", 50100.0),
        ("R4", "2026-01-04", 850, 75, 3.5, 26.0, 420.0, 27.5, "LUNCH", "Girls Hostel", 32.0),
        ("R4", "2026-01-04", 850, 75, 3.5, 26.0, 420.0, 27.5, "LUNCH", "Girls Hostel", 32.0),
        ("R5", "2026-01-05", 950, 90, 4.5, 28.0, 500.0, 29.0, "dinner ", "Boys Hostel 2", 40.0),
        ("R6", "2026-01-06", 600, 50, 1.5, 30.0, 250.0, 25.0, "Breakfast", "Girls Hostel", 25.0),
        ("R7", "2026-01-07", 1000, 95, 5.0, 32.0, 550.0, 30.0, "DINNER", "Boys Hostel 1", 51200.0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "record_id",
            "date",
            "students_registered",
            "attendance_pct",
            "menu_rating",
            "temp_c",
            "cooked_kg",
            "plate_size_cm",
            "meal",
            "hostel",
            "waste_kg",
        ],
    )


@pytest.fixture
def valid_payload() -> dict:
    return {
        "students_registered": 820,
        "attendance_pct": 76.0,
        "menu_rating": 3.4,
        "temp_c": 27.5,
        "cooked_kg": 410.0,
        "plate_size_cm": 31.0,
        "meal": "lunch",
        "hostel": "Girls Hostel",
    }
