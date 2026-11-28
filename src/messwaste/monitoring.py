"""Drift monitoring, group-level performance and the v2 retrain (PROBLEM.md s.7).

1. PSI for every numeric column: cleaned ``train.csv`` vs ``later.csv`` (10 bins).
2. v1's MAE on ``later.csv``, separately for each ``hostel``.
3. Retrain v2 on cleaned ``train.csv`` + the first 70% of ``later.csv``
   (sorted by date) and compare v1 and v2 on the last 30%.
4. Client's promotion rule: promote v2 only if its MAE on the check window is
   at least 12% lower than v1's.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from messwaste.cleaning import load_clean
from messwaste.config import load_params, resolve
from messwaste.features import build_features, feature_names
from messwaste.train import (
    make_estimator,
    register_run,
    save_model_file,
    set_champion,
    setup_mlflow,
    train_candidates,
)


# --------------------------------------------------------------------------- #
# PSI
# --------------------------------------------------------------------------- #
def _bin_edges(expected: np.ndarray, bins: int) -> np.ndarray:
    """Quantile edges taken from the reference (training) data."""
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if edges.size < 2:
        edges = np.array([expected.min(), expected.max() + 1e-9])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(expected, actual, bins: int = 10, epsilon: float = 1e-4) -> float:
    """Population Stability Index between two samples.

    PSI = sum over bins of (actual_share - expected_share) * ln(actual / expected).
    Rule of thumb used in the course: < 0.1 stable, 0.1-0.25 watch, > 0.25 drifted.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        return float("nan")

    edges = _bin_edges(expected, bins)
    exp_counts = np.histogram(expected, bins=edges)[0] / expected.size
    act_counts = np.histogram(actual, bins=edges)[0] / actual.size
    exp_counts = np.clip(exp_counts, epsilon, None)
    act_counts = np.clip(act_counts, epsilon, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))


def psi_table(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], bins: int = 10, epsilon: float = 1e-4
) -> dict[str, float]:
    """PSI for every requested numeric column, in a fixed order."""
    return {
        col: round(psi(reference[col].to_numpy(), current[col].to_numpy(), bins, epsilon), 6)
        for col in columns
        if col in reference.columns and col in current.columns
    }


def drift_verdict(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "watch"
    return "drifted"


# --------------------------------------------------------------------------- #
# per-group error
# --------------------------------------------------------------------------- #
def mae_by_group(model, frame: pd.DataFrame, group_col: str, target: str) -> dict[str, float]:
    """MAE of one model, separately for every value of ``group_col``."""
    X = build_features(frame)[feature_names()]
    preds = model.predict(X)
    errors = pd.Series(np.abs(frame[target].to_numpy() - preds), index=frame.index)
    grouped = errors.groupby(frame[group_col]).mean()
    return {str(k): round(float(v), 4) for k, v in grouped.sort_index().items()}


# --------------------------------------------------------------------------- #
# time split of later.csv
# --------------------------------------------------------------------------- #
def split_later_by_date(
    later: pd.DataFrame, fraction: float, date_col: str = "date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First ``fraction`` of the rows by date, and the remaining check window."""
    ordered = later.copy()
    ordered[date_col] = pd.to_datetime(ordered[date_col])
    ordered = ordered.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * fraction)
    return ordered.iloc[:cut].reset_index(drop=True), ordered.iloc[cut:].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# promotion rule
# --------------------------------------------------------------------------- #
def promotion_decision(mae_v1: float, mae_v2: float, min_improvement: float) -> dict[str, Any]:
    """Client's rule: promote v2 only if the check MAE is >= 12% lower."""
    improvement = (mae_v1 - mae_v2) / mae_v1 if mae_v1 else 0.0
    promote = improvement >= min_improvement
    return {
        "mae_v1": round(float(mae_v1), 4),
        "mae_v2": round(float(mae_v2), 4),
        "relative_improvement": round(float(improvement), 4),
        "min_improvement_required": float(min_improvement),
        "decision": "promote" if promote else "keep",
    }


# --------------------------------------------------------------------------- #
# full monitoring run
# --------------------------------------------------------------------------- #
def load_v1(params: dict[str, Any]) -> tuple[Any, int]:
    """Load the version-1 model (the one that went live) from the registry."""
    setup_mlflow(params)
    client = mlflow.MlflowClient()
    name = params["mlflow"]["registered_model_name"]
    summary_path = resolve(params["paths"]["reports_dir"]) / "v1_training_summary.json"
    version = 1
    if summary_path.exists():
        version = int(json.loads(summary_path.read_text(encoding="utf-8")).get("version", 1))
    try:
        return mlflow.sklearn.load_model(f"models:/{name}/{version}"), version
    except Exception as error:  # pragma: no cover - fallback path
        # The artefact folder (mlruns/) is not committed, so in a fresh clone the
        # model file cannot be downloaded. v1 is deterministic (same rows, same
        # model type, same seed), so we rebuild it from the run's own parameters
        # instead of silently comparing v1 against the promoted model on disk.
        print(f"registry artefacts unavailable ({error}); rebuilding v1 from train.csv")
        model_version = client.get_model_version(name, str(version))
        run = client.get_run(model_version.run_id)
        model_type = run.data.params.get("model_type", "linear")
        train_clean, _, _ = load_clean(params)
        X = build_features(train_clean)[feature_names()]
        y = train_clean[params["target"]].astype(float)
        return make_estimator(model_type, params).fit(X, y), version


def run_monitoring(params: dict[str, Any] | None = None, promote_models: bool = True) -> dict[str, Any]:
    params = params or load_params()
    target, group_col = params["target"], params["group_column"]
    numeric_cols = params["features"]["numeric"]
    mon = params["monitoring"]

    train_clean, later_clean, _ = load_clean(params)

    # 1. PSI for every numeric column
    psi_values = psi_table(
        train_clean,
        later_clean,
        numeric_cols,
        bins=int(mon["psi_bins"]),
        epsilon=float(mon["psi_epsilon"]),
    )
    most_drifted = max(psi_values, key=psi_values.get)

    # 2. v1 on later.csv, per hostel -- loaded from the registry, not from the
    #    file on disk, because the file already holds the promoted model
    v1_model, v1_version = load_v1(params)
    per_group = mae_by_group(v1_model, later_clean, group_col, target)
    worst_group = max(per_group, key=per_group.get)

    # 3. retrain v2 on train + first 70% of later
    fit_part, check_part = split_later_by_date(later_clean, float(mon["train_fraction_of_later"]))
    retrain_frame = pd.concat([train_clean, fit_part], ignore_index=True)

    v2 = train_candidates(
        retrain_frame,
        {"check": check_part},
        params,
        run_prefix="v2",
        register=False,
    )

    X_check = build_features(check_part)[feature_names()]
    y_check = check_part[target].astype(float)
    mae_v1_check = float(np.mean(np.abs(y_check.to_numpy() - v1_model.predict(X_check))))
    mae_v2_check = float(np.mean(np.abs(y_check.to_numpy() - v2["estimator"].predict(X_check))))

    # 4. the client's promotion rule
    decision = promotion_decision(
        mae_v1_check, mae_v2_check, float(mon["promotion_min_improvement"])
    )

    registered_version = None
    if promote_models:
        registered_version = register_run(
            v2["model_uri"],
            v2["run_id"],
            params,
            description="v2 retrained on train + first 70% of later.csv",
        )
        decision["registered_version"] = registered_version
        if decision["decision"] == "promote":
            set_champion(registered_version, params)
            save_model_file(v2["estimator"], params, version=registered_version)
            decision["champion_version"] = registered_version
        else:
            decision["champion_version"] = v1_version

    report = {
        "psi": psi_values,
        "psi_verdicts": {k: drift_verdict(v) for k, v in psi_values.items()},
        "most_drifted_feature": most_drifted,
        "mae_by_group": per_group,
        "worst_served_group": worst_group,
        "check_window": {
            "rows_fit": int(len(fit_part)),
            "rows_check": int(len(check_part)),
            "first_date_check": str(check_part["date"].min()),
            **decision,
        },
        "v2_model": v2["model"],
        "v2_run_id": v2["run_id"],
        "v2_metrics": v2["metrics"],
    }
    return report


def write_report(report: dict[str, Any], params: dict[str, Any]) -> tuple[str, str]:
    """Write reports/monitoring.json (machine) and monitoring_report.md (human)."""
    out_dir = resolve(params["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "monitoring.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# MP146 — Drift and retraining report",
        "",
        "## 1. PSI (cleaned train.csv vs later.csv, 10 bins)",
        "",
        "| column | PSI | verdict |",
        "|---|---|---|",
    ]
    for col, value in report["psi"].items():
        lines.append(f"| `{col}` | {value:.4f} | {report['psi_verdicts'][col]} |")
    lines += [
        "",
        f"**Most drifted feature: `{report['most_drifted_feature']}`** "
        f"(PSI {report['psi'][report['most_drifted_feature']]:.4f}, "
        f"{report['psi_verdicts'][report['most_drifted_feature']]}).",
        "",
        "## 2. v1's MAE on later.csv, per hostel",
        "",
        "| hostel | MAE (kg) |",
        "|---|---|",
    ]
    for group, value in report["mae_by_group"].items():
        lines.append(f"| {group} | {value:.2f} |")
    lines += [
        "",
        f"**Worst-served group: {report['worst_served_group']}** "
        f"({report['mae_by_group'][report['worst_served_group']]:.2f} kg).",
        "",
        "## 3. Retrain and comparison",
        "",
        f"v2 was trained on cleaned `train.csv` + the first "
        f"{report['check_window']['rows_fit']} rows of `later.csv` (70% by date); "
        f"both models were compared on the last {report['check_window']['rows_check']} rows "
        f"({report['check_window']['first_date_check']} onwards).",
        "",
        "| model | MAE on the check window (kg) |",
        "|---|---|",
        f"| v1 | {report['check_window']['mae_v1']:.2f} |",
        f"| v2 | {report['check_window']['mae_v2']:.2f} |",
        "",
        f"Relative improvement: **{report['check_window']['relative_improvement'] * 100:.1f}%** "
        f"(rule requires >= {report['check_window']['min_improvement_required'] * 100:.0f}%).",
        "",
        f"## Decision: **{report['check_window']['decision']}**",
        "",
    ]
    if report["check_window"]["decision"] == "promote":
        lines.append(
            f"v2 is registered as version {report['check_window'].get('registered_version')} "
            "and now carries the `champion` alias; `models/model.joblib` was overwritten "
            "with v2, so the service serves the promoted model."
        )
    else:
        lines.append("The rule was not met, so v1 stays the champion and the service is unchanged.")
    md_path = out_dir / "monitoring_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(json_path), str(md_path)


def main() -> dict[str, Any]:
    params = load_params()
    report = run_monitoring(params)
    json_path, md_path = write_report(report, params)
    print(json.dumps({k: report[k] for k in ("psi", "most_drifted_feature", "mae_by_group", "worst_served_group", "check_window")}, indent=2))
    print(f"wrote {json_path} and {md_path}")
    return report


if __name__ == "__main__":
    main()
