from __future__ import annotations

import pandas as pd
import pytest

from messwaste.cleaning import clean_frame
from messwaste.features import build_features, feature_names


def test_spelling_variants_are_collapsed(tiny_train, params):
    clean, report = clean_frame(tiny_train, params, is_train=True)
    assert set(clean["meal"].unique()) <= {"breakfast", "lunch", "dinner"}
    assert clean["meal"].nunique() == 3
    assert report["spelling_variants"]["meal"]["levels_before"] > 3


def test_unit_mixup_is_fixed_for_boys_hostel_1(tiny_train, params):
    clean, report = clean_frame(tiny_train, params, is_train=True)
    bh1 = clean[clean["hostel"] == "Boys Hostel 1"]
    others = clean[clean["hostel"] != "Boys Hostel 1"]
    assert bh1["cooked_kg"].max() < 1000
    assert bh1["cooked_kg"].max() < 3 * others["cooked_kg"].max()
    assert report["unit_mixup"]["rows_fixed"] == 2


def test_duplicate_rows_are_dropped(tiny_train, params):
    clean, report = clean_frame(tiny_train, params, is_train=True)
    assert not clean.duplicated().any()
    assert report["duplicate_rows"]["rows_removed"] == 1
    assert len(clean) == len(tiny_train) - 1


def test_build_features_has_fixed_columns(tiny_train, params):
    clean, _ = clean_frame(tiny_train, params, is_train=True)
    features = build_features(clean)
    assert list(features.columns) == feature_names()
    assert len(feature_names()) == 15
    assert features["meal_lunch"].sum() == 2
    assert features.isna().sum().sum() == 0


def test_cooked_per_eater_is_a_ratio(tiny_train, params):
    clean, _ = clean_frame(tiny_train, params, is_train=True)
    features = build_features(clean)
    row = clean.iloc[0]
    eaters = row["students_registered"] * row["attendance_pct"] / 100
    assert features.loc[0, "cooked_per_eater"] == pytest.approx(row["cooked_kg"] / eaters, rel=1e-9)
