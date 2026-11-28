from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def load_app():
    spec = importlib.util.spec_from_file_location("mp146_app", ROOT / "app" / "main.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["mp146_app"] = module
    spec.loader.exec_module(module)
    return module.app


@pytest.fixture(scope="module")
def client():
    with TestClient(load_app()) as test_client:
        yield test_client


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_a_number(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"prediction", "unit", "model_version"}
    assert isinstance(body["prediction"], float)
    assert 0 <= body["prediction"] < 500
    assert body["unit"] == "kg"


def test_prediction_is_repeatable(client, valid_payload):
    first = client.post("/predict", json=valid_payload).json()["prediction"]
    second = client.post("/predict", json=valid_payload).json()["prediction"]
    assert first == second


def test_plate_size_above_45_is_rejected(client, valid_payload):
    response = client.post("/predict", json={**valid_payload, "plate_size_cm": 45.1})
    assert response.status_code == 422


def test_plate_size_of_exactly_45_is_accepted(client, valid_payload):
    response = client.post("/predict", json={**valid_payload, "plate_size_cm": 45})
    assert response.status_code == 200


def test_temp_below_4_is_rejected(client, valid_payload):
    response = client.post("/predict", json={**valid_payload, "temp_c": 3.9})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "temp_c"


def test_temp_of_exactly_4_is_accepted(client, valid_payload):
    response = client.post("/predict", json={**valid_payload, "temp_c": 4})
    assert response.status_code == 200


@pytest.mark.parametrize("missing", ["cooked_kg", "meal", "hostel", "attendance_pct"])
def test_missing_field_is_rejected(client, valid_payload, missing):
    payload = {k: v for k, v in valid_payload.items() if k != missing}
    assert client.post("/predict", json=payload).status_code == 422


def test_meal_spelling_is_normalised(client, valid_payload):
    shouty = client.post("/predict", json={**valid_payload, "meal": " DINNER. "})
    plain = client.post("/predict", json={**valid_payload, "meal": "dinner"})
    assert shouty.status_code == 200
    assert shouty.json()["prediction"] == plain.json()["prediction"]


def test_unknown_meal_is_rejected(client, valid_payload):
    assert client.post("/predict", json={**valid_payload, "meal": "brunch"}).status_code == 422
