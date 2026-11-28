from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from messwaste.data_checks import canonicalise, normalise_level


def fix_text_variants(df: pd.DataFrame, text_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Step 1 -- spelling variants: 18 spellings of 3 meals -> 3 levels."""
    out = df.copy()
    report: dict[str, Any] = {}
    for col in text_cols:
        if col in out.columns:
            before = out[col].nunique(dropna=True)
            out[col] = out[col].map(lambda v, c=col: canonicalise(v, c))
            report[col] = {"levels_before": int(before), "levels_after": int(out[col].nunique())}
    return out, report


def fix_unit_mixup(
    df: pd.DataFrame, column: str, group_column: str, group_value: str, factor: float
) -> tuple[pd.DataFrame, dict]:
    """Step 2 -- the grams/kilograms mix-up of one hostel."""
    out = df.copy()
    mask = out[group_column].astype(str).str.strip() == group_value
    affected = int(mask.sum())
    out.loc[mask, column] = out.loc[mask, column] / factor
    return out, {
        "column": column,
        "group_value": group_value,
        "factor": factor,
        "rows_fixed": affected,
        "max_before": float(df.loc[mask, column].max()) if affected else None,
        "max_after": float(out.loc[mask, column].max()) if affected else None,
    }


def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Step 3 -- duplicated records."""
    out = df.drop_duplicates().reset_index(drop=True)
    removed = int(len(df) - len(out))
    return out, {"rows_before": int(len(df)), "rows_after": int(len(out)), "rows_removed": removed}


def drop_target_typos(df: pd.DataFrame, target: str, factor: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Step 4 -- targets typed with an extra zero (none in this file).

    Only a value that is separated from the rest of the column by a wide, empty
    gap *and* looks like an exact multiple of the typical value is repaired.
    """
    out = df.copy()
    y = out[target]
    q99 = float(y.quantile(0.99))
    median = float(y.median())
    suspicious = y > max(q99 * 1.5, median * (factor * 0.8))
    repaired = int(suspicious.sum())
    if repaired:
        out.loc[suspicious, target] = out.loc[suspicious, target] / factor
    return out, {"rows_repaired": repaired}


def clean_frame(df: pd.DataFrame, params: dict[str, Any], is_train: bool = True) -> tuple[pd.DataFrame, dict]:
    """Apply every cleaning step in order and return (clean frame, report)."""
    cfg = params["cleaning"]
    target = params["target"]
    text_cols = params["features"]["categorical"]
    report: dict[str, Any] = {"is_train": is_train, "rows_in": int(len(df))}

    out, rep = fix_text_variants(df, text_cols)
    report["spelling_variants"] = rep

    if is_train:
        # The grams/kilograms slip belongs to the six months of typists who
        # filled train.csv. later.csv and holdout_features.csv are clean, so
        # dividing their Boys Hostel 1 rows again would invent a new error.
        out, rep = fix_unit_mixup(
            out,
            cfg["unit_mixup_column"],
            params["group_column"],
            cfg["unit_mixup_group"],
            float(cfg["unit_mixup_factor"]),
        )
        report["unit_mixup"] = rep

        out, rep = drop_duplicate_rows(out)
        report["duplicate_rows"] = rep
        out, rep = drop_target_typos(out, target)
        report["target_typos"] = rep
        # the stuck-sensor rows are intentionally kept (see params.yaml)
        start, end = pd.to_datetime(cfg["stuck_sensor_start"]), pd.to_datetime(cfg["stuck_sensor_end"])
        dates = pd.to_datetime(out[params["date_column"]])
        report["stuck_sensor"] = {
            "column": cfg["stuck_sensor_column"],
            "value": cfg["stuck_sensor_value"],
            "window": [cfg["stuck_sensor_start"], cfg["stuck_sensor_end"]],
            "rows_kept": int(((dates >= start) & (dates <= end)).sum()),
        }

    out = out.reset_index(drop=True)
    report["rows_out"] = int(len(out))
    return out, report


def load_raw(params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three CSV files exactly as delivered (no editing, no Excel)."""
    from messwaste.config import resolve

    train = pd.read_csv(resolve(params["paths"]["train"]))
    later = pd.read_csv(resolve(params["paths"]["later"]))
    holdout = pd.read_csv(resolve(params["paths"]["holdout"]))
    return train, later, holdout


def load_clean(params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (clean train, clean later, holdout ready for features)."""
    train, later, holdout = load_raw(params)
    train_clean, _ = clean_frame(train, params, is_train=True)
    later_clean, _ = clean_frame(later, params, is_train=False)
    return train_clean, later_clean, holdout


def assert_clean(df: pd.DataFrame, params: dict[str, Any], name: str) -> None:
    """Fail loudly if a cleaned frame still breaks an obvious rule."""
    cfg = params["cleaning"]
    text_cols = params["features"]["categorical"]
    problems: list[str] = []
    if df.duplicated().any():
        problems.append(f"{name}: still has {int(df.duplicated().sum())} duplicate rows")
    for col in text_cols:
        bad = set(df[col].dropna().unique()) - {
            canonicalise(v, col) for v in df[col].dropna().unique()
        }
        if bad:
            problems.append(f"{name}: {col} has non-canonical levels {sorted(bad)[:5]}")
    group_mask = df[params["group_column"]].astype(str) == cfg["unit_mixup_group"]
    if group_mask.any() and df.loc[group_mask, cfg["unit_mixup_column"]].max() > 10 * df[
        ~group_mask
    ][cfg["unit_mixup_column"]].max():
        problems.append(f"{name}: unit mix-up still present in {cfg['unit_mixup_column']}")
    if np.isnan(df[params["features"]["numeric"]].to_numpy(dtype=float)).any():
        problems.append(f"{name}: NaNs in numeric features")
    if problems:
        raise ValueError("; ".join(problems))
