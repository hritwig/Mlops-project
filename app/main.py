"""MP146 prediction service --- FastAPI.

    GET  /health   -> {"status": "ok", ...}
    POST /predict  -> {"prediction": <kg>, ...}

The two client rules live in the pydantic schema, so a bad request is rejected
with 422 before it ever reaches the model:

1. ``plate_size_cm`` above 45 is impossible for us.
2. ``temp_c`` below 4 is always a typing mistake.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
1
import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from messwaste.data_checks import canonicalise  # noqa: E402
from messwaste.features import build_features, feature_names  # noqa: E402
from messwaste.logging_conf import configure_logging, log_event  # noqa: E402

PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
MODEL_PATH = ROOT / PARAMS["service"]["model_path"]
MAX_PLATE_CM = float(PARAMS["service"]["max_plate_size_cm"])
MIN_TEMP_C = float(PARAMS["service"]["min_temp_c"])

logger = configure_logging()


# --------------------------------------------------------------------------- #
# request / response schema
# --------------------------------------------------------------------------- #
class PredictRequest(BaseModel):
    """Exactly the eight fields the client sends (PROBLEM.md section 5)."""

    model_config = ConfigDict(extra="ignore")

    students_registered: int = Field(..., ge=1, le=5000, description="students registered for the mess")
    attendance_pct: float = Field(..., ge=0, le=100, description="share of registered students who ate")
    menu_rating: float = Field(..., ge=0, le=5, description="average rating of the dish, in stars")
    temp_c: float = Field(..., ge=MIN_TEMP_C, le=60, description="temperature at meal time, deg C")
    cooked_kg: float = Field(..., ge=0, le=5000, description="food cooked, kg")
    plate_size_cm: float = Field(..., gt=0, le=MAX_PLATE_CM, description="plate diameter, cm")
    meal: str = Field(..., description="breakfast, lunch or dinner")
    hostel: str = Field(..., description="Boys Hostel 1, Boys Hostel 2 or Girls Hostel")

    @field_validator("meal")
    @classmethod
    def _check_meal(cls, value: str) -> str:
        level = canonicalise(value, "meal")
        if level not in {"breakfast", "lunch", "dinner"}:
            raise ValueError("meal must be one of: breakfast, lunch, dinner")
        return level

    @field_validator("hostel")
    @classmethod
    def _check_hostel(cls, value: str) -> str:
        level = value.strip()
        if level not in {"Boys Hostel 1", "Boys Hostel 2", "Girls Hostel"}:
            raise ValueError("hostel must be one of: Boys Hostel 1, Boys Hostel 2, Girls Hostel")
        return level


class PredictResponse(BaseModel):
    prediction: float = Field(..., description="predicted food waste after the meal, kg")
    unit: Literal["kg"] = "kg"
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    model_version: str
    model_source: str


# --------------------------------------------------------------------------- #
# model lifecycle
# --------------------------------------------------------------------------- #
def load_model_bundle(path: Path = MODEL_PATH) -> dict:
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise RuntimeError(f"{path} does not contain a model bundle")
    return payload


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = load_model_bundle()
    app.state.model = bundle["model"]
    app.state.model_version = f"v{bundle['version']}" if bundle.get("version") else "unversioned"
    app.state.model_source = (
        f"{bundle.get('registered_model_name', 'model')} "
        f"version {bundle.get('version', '?')} -> {MODEL_PATH.name}"
    )
    log_event(logger, "model_loaded", model_source=app.state.model_source)
    yield
    log_event(logger, "service_stopped")


app = FastAPI(
    title="MP146 Hostel Mess Food Waste API",
    version="1.0.0",
    description="Predicts the food thrown away after a meal (kg) for the Patna University hostel mess.",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Readiness and liveness probe target."""
    return HealthResponse(
        status="ok",
        model_loaded=hasattr(request.app.state, "model"),
        model_version=getattr(request.app.state, "model_version", "not loaded"),
        model_source=getattr(request.app.state, "model_source", "not loaded"),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict the waste for one meal."""
    record = payload.model_dump()
    frame = pd.DataFrame([record])
    features = build_features(frame)[feature_names()]

    model = request.app.state.model
    value = float(model.predict(features)[0])
    value = max(value, 0.0)

    log_event(
        logger,
        "prediction",
        meal=record["meal"],
        hostel=record["hostel"],
        students_registered=record["students_registered"],
        cooked_kg=record["cooked_kg"],
        prediction_kg=round(value, 3),
        model_version=getattr(request.app.state, "model_version", "unknown"),
    )
    return PredictResponse(
        prediction=round(value, 3),
        model_version=getattr(request.app.state, "model_version", "unknown"),
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    log_event(logger, "invalid_request", detail=str(exc), path=str(request.url.path))
    return JSONResponse(status_code=422, content={"detail": str(exc)})
