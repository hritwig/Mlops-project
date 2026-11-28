from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# canonical spellings for the text columns we know about
CANONICAL = {
    "meal": {"breakfast", "lunch", "dinner", "snack"},
}

ABBREVIATIONS = {
    "bre": "breakfast",
    "brek": "breakfast",
    "bfast": "breakfast",
    "lun": "lunch",
    "din": "dinner",
    "dinn": "dinner",
}

# numbers people type instead of leaving a reading blank
MAGIC_NUMBERS = {1, -1, 9, -9, 99, -99, 999, -999, 9999, -9999, 99999, -99999}
# unit factors a careless office could have used by mistake
UNIT_FACTORS = (10, 12, 60, 100, 1000)


# --------------------------------------------------------------------------- #
# 1. leaking_column
# --------------------------------------------------------------------------- #
def check_leaking_column(
    train: pd.DataFrame, holdout: pd.DataFrame, target: str
) -> dict[str, Any]:
    """A post-event column is one the holdout cannot have.

    Test 1: the column exists in ``train`` but not in ``holdout_features``.
    Test 2: it is almost a copy of the target (|r| > 0.98).
    """
    train_cols = set(train.columns)
    holdout_cols = set(holdout.columns)
    missing_from_holdout = sorted(train_cols - holdout_cols - {target})

    numeric = train.select_dtypes("number")
    suspects = []
    for col in missing_from_holdout:
        if col in numeric.columns and target in numeric.columns:
            corr = abs(float(numeric[col].corr(numeric[target])))
            if corr > 0.98:
                suspects.append(col)

    present = bool(suspects)
    return {
        "present": present,
        "column": suspects[0] if present else None,
        "_evidence": {
            "columns_only_in_train": missing_from_holdout,
            "note": "waste_kg is the target itself, not a feature",
        },
    }


# --------------------------------------------------------------------------- #
# 2. unit_mixup
# --------------------------------------------------------------------------- #
def check_unit_mixup(
    train: pd.DataFrame, group_col: str, numeric_cols: list[str]
) -> dict[str, Any]:
    """Look for a group whose values sit ~10/12/60/100/1000x away from the rest."""
    best: dict[str, Any] = {"present": False, "column": None, "group_value": None, "factor": None}
    best_distance = 0.0

    for col in numeric_cols:
        if col not in train.columns:
            continue
        for group_value, sub in train.groupby(group_col)[col]:
            others = train.loc[train[group_col] != group_value, col]
            if others.empty:
                continue
            reference = float(others.median())
            group_median = float(sub.median())
            if reference <= 0 or group_median <= 0:
                continue
            ratio = group_median / reference
            for factor in UNIT_FACTORS:
                for candidate in (factor, 1.0 / factor):
                    # log-distance to the exact unit conversion
                    distance = abs(np.log(ratio / candidate))
                    if distance < 0.15 and distance > best_distance:
                        best_distance = distance
                        best = {
                            "present": True,
                            "column": col,
                            "group_value": str(group_value),
                            "factor": float(max(candidate, 1.0 / candidate)),
                        }
    return best


# --------------------------------------------------------------------------- #
# 3. sentinel_value
# --------------------------------------------------------------------------- #
def check_sentinel_value(train: pd.DataFrame, numeric_cols: list[str]) -> dict[str, Any]:
    """A magic number repeated many times where a blank should have been."""
    for col in numeric_cols:
        if col not in train.columns:
            continue
        values = train[col].dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1) or 1.0
        median = float(values.median())
        counts = values.value_counts()
        for value, count in counts.items():
            if count < 5:
                continue
            is_magic = float(value) in MAGIC_NUMBERS
            far_away = abs(float(value) - median) > 5 * iqr
            if is_magic and far_away:
                return {
                    "present": True,
                    "column": col,
                    "value": float(value),
                    "count": int(count),
                }
    return {"present": False, "column": None, "value": None, "count": None}


# --------------------------------------------------------------------------- #
# 4. duplicate_rows
# --------------------------------------------------------------------------- #
def check_duplicate_rows(train: pd.DataFrame) -> dict[str, Any]:
    """Number of EXTRA copies (rows you would delete)."""
    extra = int(train.duplicated().sum())
    return {"present": extra > 0, "count": extra}


# --------------------------------------------------------------------------- #
# 5. stuck_sensor
# --------------------------------------------------------------------------- #
def check_stuck_sensor(
    train: pd.DataFrame, date_col: str, numeric_cols: list[str], min_run: int = 10
) -> dict[str, Any]:
    """Longest run of an unchanged reading on consecutive dates."""
    frame = train.copy()
    frame[date_col] = pd.to_datetime(frame[date_col])
    frame = frame.sort_values(date_col, kind="mergesort")

    best: dict[str, Any] = {"present": False, "column": None, "start_date": None, "end_date": None}
    best_days = 0
    for col in numeric_cols:
        if col not in frame.columns:
            continue
        values = frame[col].to_numpy()
        dates = frame[date_col].to_numpy()
        run_start = 0
        for i in range(1, len(values) + 1):
            if i == len(values) or values[i] != values[run_start]:
                run_len = i - run_start
                if run_len >= min_run:
                    start = pd.Timestamp(dates[run_start])
                    end = pd.Timestamp(dates[i - 1])
                    days = (end - start).days
                    # a real stuck sensor spans several days, not one busy day
                    if days >= 3 and days > best_days:
                        best_days = days
                        best = {
                            "present": True,
                            "column": col,
                            "start_date": start.strftime("%Y-%m-%d"),
                            "end_date": end.strftime("%Y-%m-%d"),
                            "_value": float(values[run_start]),
                            "_rows": int(run_len),
                        }
                run_start = i
    return best


# --------------------------------------------------------------------------- #
# 6. target_typos
# --------------------------------------------------------------------------- #
def check_target_typos(train: pd.DataFrame, target: str) -> dict[str, Any]:
    """A small cluster of targets far above the rest, with an empty gap below it."""
    y = np.sort(train[target].dropna().to_numpy(dtype=float))
    if len(y) < 20:
        return {"present": False, "count": None}
    diffs = np.diff(y)
    gap_index = int(np.argmax(diffs))
    gap = float(diffs[gap_index])
    iqr = float(np.subtract(*np.percentile(y, [75, 25])))
    below = y[: gap_index + 1]
    above = y[gap_index + 1 :]
    count = int(len(above))
    ratio = float(np.median(above) / np.median(below)) if count else 0.0
    # a typing slip of one extra zero: few rows, 10x bigger, real gap
    present = bool(
        count > 0
        and count <= 0.05 * len(y)
        and ratio > 5
        and gap > 3 * iqr
    )
    return {"present": present, "count": count if present else None}


# --------------------------------------------------------------------------- #
# 7. spelling_variants
# --------------------------------------------------------------------------- #
# the real categories of every text column (used to restore the canonical case)
CANONICAL_LEVELS: dict[str, list[str]] = {
    "meal": ["breakfast", "lunch", "dinner"],
    "hostel": ["Boys Hostel 1", "Boys Hostel 2", "Girls Hostel"],
}


def normalise_level(value: Any) -> str:
    """Canonical form of one text level: trim, lower, drop '.', expand short forms."""
    text = str(value).strip().lower()
    text = text.rstrip(".").rstrip()
    return ABBREVIATIONS.get(text, text)


def canonicalise(value: Any, column: str) -> str:
    """Spelling variants -> the real category, with the official capitalisation.

    ``meal`` is lower case in the clean files; ``hostel`` keeps its capitals
    ("Boys Hostel 1"), so it must not be lower-cased blindly.
    """
    if column == "meal":
        return normalise_level(value)
    text = str(value).strip()
    for level in CANONICAL_LEVELS.get(column, []):
        if text.lower() == level.lower():
            return level
    return text


def check_spelling_variants(
    train: pd.DataFrame, later: pd.DataFrame, text_cols: list[str]
) -> dict[str, Any]:
    """One text column written the same way several different ways."""
    best: dict[str, Any] = {"present": False, "column": None, "true_levels": None}
    worst_excess = 0
    for col in text_cols:
        if col not in train.columns:
            continue
        raw_levels = train[col].dropna().astype(str).nunique()
        clean_levels = train[col].dropna().map(lambda v, c=col: canonicalise(v, c)).nunique()
        excess = raw_levels - clean_levels
        if excess > worst_excess:
            worst_excess = excess
            true_levels = clean_levels
            if col in later.columns:
                true_levels = int(
                    later[col].dropna().map(lambda v, c=col: canonicalise(v, c)).nunique()
                )
            best = {
                "present": True,
                "column": col,
                "true_levels": int(true_levels),
                "_raw_levels": int(raw_levels),
            }
    return best


# --------------------------------------------------------------------------- #
# all seven
# --------------------------------------------------------------------------- #
def run_all_checks(
    train: pd.DataFrame,
    later: pd.DataFrame,
    holdout: pd.DataFrame,
    target: str,
    date_col: str,
    group_col: str,
    numeric_cols: list[str],
    text_cols: list[str],
) -> dict[str, dict[str, Any]]:
    """Run the seven checks and return the ``data_issues`` block."""
    return {
        "leaking_column": check_leaking_column(train, holdout, target),
        "unit_mixup": check_unit_mixup(train, group_col, numeric_cols),
        "sentinel_value": check_sentinel_value(train, numeric_cols),
        "duplicate_rows": check_duplicate_rows(train),
        "stuck_sensor": check_stuck_sensor(train, date_col, numeric_cols),
        "target_typos": check_target_typos(train, target),
        "spelling_variants": check_spelling_variants(train, later, text_cols),
    }


def public_view(block: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Drop the ``_evidence`` keys (they start with '_') before writing YAML."""
    out: dict[str, dict[str, Any]] = {}
    for kind, details in block.items():
        out[kind] = {k: v for k, v in details.items() if not k.startswith("_")}
    return out


if __name__ == "__main__":  # pragma: no cover - manual run
    import yaml

    from messwaste.config import load_params, resolve

    params = load_params()
    train = pd.read_csv(resolve(params["paths"]["train"]))
    later = pd.read_csv(resolve(params["paths"]["later"]))
    holdout = pd.read_csv(resolve(params["paths"]["holdout"]))
    block = run_all_checks(
        train,
        later,
        holdout,
        params["target"],
        params["date_column"],
        params["group_column"],
        params["features"]["numeric"],
        params["features"]["categorical"],
    )
    print(yaml.safe_dump(public_view(block), sort_keys=False))
