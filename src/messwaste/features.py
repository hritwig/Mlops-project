from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

MEAL_LEVELS = ["breakfast", "lunch", "dinner"]
HOSTEL_LEVELS = ["Boys Hostel 1", "Boys Hostel 2", "Girls Hostel"]


def build_features(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Turn a cleaned frame into the model matrix (fixed column order)."""
    meal_col, hostel_col = "meal", "hostel"
    eaters = df["students_registered"].astype(float) * df["attendance_pct"].astype(float) / 100.0
    eaters = eaters.replace(0, np.nan).fillna(df["students_registered"].astype(float))

    out = pd.DataFrame(
        {
            "students_registered": df["students_registered"].astype(float),
            "attendance_pct": df["attendance_pct"].astype(float),
            "menu_rating": df["menu_rating"].astype(float),
            "temp_c": df["temp_c"].astype(float),
            "cooked_kg": df["cooked_kg"].astype(float),
            "plate_size_cm": df["plate_size_cm"].astype(float),
            "eaters": eaters,
            "cooked_per_eater": df["cooked_kg"].astype(float) / eaters,
            "plate_area": df["plate_size_cm"].astype(float) ** 2,
        },
        index=df.index,
    )
    for level in MEAL_LEVELS:
        out[f"meal_{level}"] = (df[meal_col].astype(str) == level).astype(int)
    for level in HOSTEL_LEVELS:
        key = level.lower().replace(" ", "_")
        out[f"hostel_{key}"] = (df[hostel_col].astype(str) == level).astype(int)
    return out


def feature_names() -> list[str]:
    """Column order produced by :func:`build_features`."""
    names = [
        "students_registered",
        "attendance_pct",
        "menu_rating",
        "temp_c",
        "cooked_kg",
        "plate_size_cm",
        "eaters",
        "cooked_per_eater",
        "plate_area",
    ]
    names += [f"meal_{level}" for level in MEAL_LEVELS]
    names += [f"hostel_{level.lower().replace(' ', '_')}" for level in HOSTEL_LEVELS]
    return names


def build_features_from_records(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Same matrix, built from API-style dictionaries (already canonical levels)."""
    frame = pd.DataFrame(list(records))
    return build_features(frame)[feature_names()]
