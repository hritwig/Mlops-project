from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow
import pandas as pd

from messwaste.cleaning import clean_frame, load_raw
from messwaste.config import load_params, resolve
from messwaste.features import build_features, feature_names
from messwaste.train import setup_mlflow


def load_champion(params: dict[str, Any]) -> tuple[Any, str]:
    """Return (model, provenance string)."""
    setup_mlflow(params)
    name = params["mlflow"]["registered_model_name"]
    alias = params["mlflow"]["champion_alias"]
    try:
        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(name, alias)
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        return model, f"mlflow registry {name}@{alias} (version {version.version})"
    except Exception as error:  # pragma: no cover - fallback path
        print(f"registry unavailable ({error}); falling back to models/model.joblib")
        payload = joblib.load(resolve(params["paths"]["model"]))
        return payload["model"], "models/model.joblib"


def predict_frame(model, frame: pd.DataFrame) -> pd.Series:
    """Predict waste_kg for a cleaned feature frame, never below zero."""
    X = build_features(frame)[feature_names()]
    preds = model.predict(X)
    return pd.Series(preds, index=frame.index).clip(lower=0.0)


def main() -> pd.DataFrame:
    params = load_params()
    _, _, holdout_raw = load_raw(params)
    holdout, _ = clean_frame(holdout_raw, params, is_train=False)

    model, provenance = load_champion(params)
    preds = predict_frame(model, holdout)

    out = pd.DataFrame(
        {"record_id": holdout["record_id"].astype(str), "prediction": preds.round(3).to_numpy()}
    )
    path = resolve(params["paths"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    summary = {
        "rows": int(len(out)),
        "model_source": provenance,
        "prediction_min": float(out["prediction"].min()),
        "prediction_mean": float(out["prediction"].mean()),
        "prediction_max": float(out["prediction"].max()),
        "path": str(path),
    }
    report = resolve(params["paths"]["reports_dir"]) / "prediction_summary.json"
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    main()
