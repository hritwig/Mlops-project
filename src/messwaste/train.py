from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from messwaste.cleaning import load_clean
from messwaste.config import ROOT, load_params, resolve, sha256_of
from messwaste.features import build_features, feature_names


# --------------------------------------------------------------------------- #
# estimators
# --------------------------------------------------------------------------- #
def make_estimator(name: str, params: dict[str, Any]) -> Pipeline:
    """Build one candidate model from params.yaml."""
    cfg = params["model"]
    if name == "linear":
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if name == "ridge":
        return Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=float(cfg["ridge_alpha"])))]
        )
    if name == "gradient_boosting":
        return Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=int(cfg["hgb_max_iter"]),
                        learning_rate=float(cfg["hgb_learning_rate"]),
                        random_state=int(cfg["random_state"]),
                    ),
                )
            ]
        )
    raise ValueError(f"unknown candidate model: {name}")


def cross_val_mae(estimator, X: pd.DataFrame, y: pd.Series, folds: int, seed: int) -> float:
    """Mean absolute error averaged over K folds of the training data."""
    from sklearn.base import clone

    errors = []
    for train_idx, valid_idx in KFold(folds, shuffle=True, random_state=seed).split(X):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        errors.append(mean_absolute_error(y.iloc[valid_idx], model.predict(X.iloc[valid_idx])))
    return float(np.mean(errors))


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def setup_mlflow(params: dict[str, Any]) -> str:
    """Point MLflow at the SQLite file in the repository root."""
    uri = params["mlflow"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + str(ROOT / uri.replace("sqlite:///", ""))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    return uri


def log_metrics_for(pred: np.ndarray, truth: pd.Series) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(mean_squared_error(truth, pred) ** 0.5),
        "r2": float(r2_score(truth, pred)),
    }


# --------------------------------------------------------------------------- #
# v1
# --------------------------------------------------------------------------- #
def train_candidates(
    train_frame: pd.DataFrame,
    eval_frames: dict[str, pd.DataFrame],
    params: dict[str, Any],
    run_prefix: str = "v1",
    register: bool = False,
) -> dict[str, Any]:
    """Train every candidate, log one MLflow run each, return the best one.

    ``eval_frames`` maps a metric suffix to a frame with a target column, e.g.
    ``{"later": later_clean}`` -> metrics ``mae_later``, ``rmse_later`` ...
    """
    setup_mlflow(params)
    target = params["target"]
    seed = int(params["model"]["random_state"])

    X = build_features(train_frame)[feature_names()]
    y = train_frame[target].astype(float)
    data_sha = sha256_of(resolve(params["paths"]["train"]))

    rows = []
    for name in params["model"]["candidates"]:
        estimator = make_estimator(name, params)
        mae_cv = cross_val_mae(estimator, X, y, folds=5, seed=seed)
        model = make_estimator(name, params).fit(X, y)

        metrics = {"mae_cv": mae_cv}
        train_scores = log_metrics_for(model.predict(X), y)
        metrics["mae_train"] = train_scores["mae"]
        metrics["rmse_train"] = train_scores["rmse"]
        metrics["r2_train"] = train_scores["r2"]

        for suffix, frame in eval_frames.items():
            if frame is None or frame.empty:
                continue
            Xe = build_features(frame)[feature_names()]
            ye = frame[target].astype(float)
            ev = log_metrics_for(model.predict(Xe), ye)
            metrics[f"mae_{suffix}"] = ev["mae"]
            metrics[f"rmse_{suffix}"] = ev["rmse"]

        with mlflow.start_run(run_name=f"{run_prefix}_{name}") as run:
            mlflow.log_params(
                {
                    "data_sha256": data_sha,
                    "model_type": name,
                    "run_prefix": run_prefix,
                    "n_features": len(feature_names()),
                    "features": ",".join(feature_names()),
                    "n_train_rows": int(len(X)),
                    "cv_folds": 5,
                    "random_state": seed,
                    "target": target,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"stage": run_prefix, "problem_id": "MP146", "group_id": "G244"})
            model_info = mlflow.sklearn.log_model(
                model, "model", serialization_format="cloudpickle"
            )
            run_id = run.info.run_id

        rows.append(
            {
                "model": name,
                "run_id": run_id,
                "model_uri": model_info.model_uri,
                "metrics": metrics,
                "estimator": model,
            }
        )
        print(f"[{run_prefix}] {name:20s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    best = min(rows, key=lambda r: r["metrics"]["mae_cv"])
    best["all_runs"] = rows
    best["X"] = X
    best["y"] = y
    print(f"[{run_prefix}] best candidate = {best['model']} (run {best['run_id']})")

    if register:
        version = register_run(
            best["model_uri"],
            best["run_id"],
            params,
            description=f"{run_prefix} best model ({best['model']})",
        )
        best["version"] = version
    return best


def register_run(
    model_uri: str, run_id: str, params: dict[str, Any], description: str = ""
) -> int:
    """Create a new version of the registered model from a logged model.

    ``model_uri`` is the URI returned by ``log_model`` (``models:/m-...``).
    MLflow 3 keeps logged models outside the run's artifact folder, so the old
    ``runs:/<run_id>/model`` source cannot be loaded back in 3.18.
    """
    client = mlflow.MlflowClient()
    name = params["mlflow"]["registered_model_name"]
    try:
        client.create_registered_model(name)
    except Exception:  # already exists
        pass
    version = client.create_model_version(
        name=name,
        source=model_uri,
        run_id=run_id,
        description=description,
    )
    print(f"registered {name} version {version.version}")
    return int(version.version)


def set_champion(version: int, params: dict[str, Any]) -> None:
    """Give one version the ``champion`` alias (the service loads that one)."""
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(
        params["mlflow"]["registered_model_name"],
        params["mlflow"]["champion_alias"],
        str(version),
    )
    print(f"alias {params['mlflow']['champion_alias']} -> version {version}")


def save_model_file(model, params: dict[str, Any], version: int | None = None) -> Path:
    """Also write a plain joblib copy for the FastAPI service.

    The file carries the registry version it came from, so ``/health`` can say
    which champion the container is actually serving.
    """
    path = resolve(params["paths"]["model"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": feature_names(),
            "target": params["target"],
            "version": version,
            "registered_model_name": params["mlflow"]["registered_model_name"],
        },
        path,
    )
    print(f"saved {path}")
    return path


def main() -> dict[str, Any]:
    params = load_params()
    train_frame, later_clean, _ = load_clean(params)
    best = train_candidates(
        train_frame, {"later": later_clean}, params, run_prefix="v1", register=True
    )
    set_champion(best["version"], params)
    save_model_file(best["estimator"], params, version=best["version"])

    summary = {
        "run_id": best["run_id"],
        "model": best["model"],
        "metrics": best["metrics"],
        "version": best["version"],
    }
    out = resolve(params["paths"]["reports_dir"]) / "v1_training_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
