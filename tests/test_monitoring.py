from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from messwaste.monitoring import (
    drift_verdict,
    mae_by_group,
    promotion_decision,
    psi,
    psi_table,
    split_later_by_date,
)


def test_psi_is_zero_for_identical_samples():
    rng = np.random.default_rng(0)
    data = rng.normal(30, 5, 500)
    assert psi(data, data, bins=10) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_when_the_distribution_moves():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 2000)
    small_shift = psi(reference, rng.normal(0.2, 1, 2000), bins=10)
    big_shift = psi(reference, rng.normal(4.0, 1, 2000), bins=10)
    assert 0 < small_shift < big_shift
    assert big_shift > 0.25


def test_psi_is_finite_with_an_empty_bin():
    reference = np.zeros(100)
    current = np.array([0.0] * 50 + [10.0] * 50)
    assert np.isfinite(psi(reference, current, bins=10))


def test_drift_verdict_thresholds():
    assert drift_verdict(0.05) == "stable"
    assert drift_verdict(0.15) == "watch"
    assert drift_verdict(0.4) == "drifted"


def test_psi_table_covers_every_numeric_column():
    train = pd.DataFrame({"temp_c": np.linspace(0, 40, 100), "plate_size_cm": np.linspace(22, 32, 100)})
    later = pd.DataFrame({"temp_c": np.linspace(5, 44, 100), "plate_size_cm": np.linspace(26, 36, 100)})
    table = psi_table(train, later, ["temp_c", "plate_size_cm"], bins=10)
    assert set(table) == {"temp_c", "plate_size_cm"}
    assert table["plate_size_cm"] > 0.25


def test_split_later_by_date_keeps_the_order():
    later = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-07-03", "2026-07-01", "2026-07-02", "2026-07-04"] * 5),
            "value": range(20),
        }
    )
    fit, check = split_later_by_date(later, 0.7)
    assert len(fit) == 14 and len(check) == 6
    assert fit["date"].is_monotonic_increasing and check["date"].is_monotonic_increasing
    assert fit["date"].max() <= check["date"].min()


class _MeanModel:
    """Predicts the training mean -- enough to test the per-group error."""

    def __init__(self, value: float):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_mae_by_group_splits_the_error():
    frame = pd.DataFrame(
        {
            "students_registered": [800] * 6,
            "attendance_pct": [70] * 6,
            "menu_rating": [3.0] * 6,
            "temp_c": [25.0] * 6,
            "cooked_kg": [400.0] * 6,
            "plate_size_cm": [28.0] * 6,
            "meal": ["lunch"] * 6,
            "hostel": ["Boys Hostel 1", "Boys Hostel 1", "Boys Hostel 2", "Boys Hostel 2", "Girls Hostel", "Girls Hostel"],
            "waste_kg": [40.0, 60.0, 30.0, 40.0, 30.0, 31.0],
        }
    )
    table = mae_by_group(_MeanModel(35.0), frame, "hostel", "waste_kg")
    assert table["Boys Hostel 1"] == pytest.approx(15.0)
    assert table["Boys Hostel 2"] == pytest.approx(5.0)
    assert table["Girls Hostel"] == pytest.approx(4.5)


def test_promotion_rule_needs_twelve_percent():
    assert promotion_decision(10.0, 8.5, 0.12)["decision"] == "promote"
    assert promotion_decision(10.0, 8.9, 0.12)["decision"] == "keep"
    assert promotion_decision(10.0, 11.0, 0.12)["decision"] == "keep"
    assert promotion_decision(10.0, 5.0, 0.12)["relative_improvement"] == pytest.approx(0.5)
