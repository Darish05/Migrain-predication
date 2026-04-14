from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from app import app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def payload() -> dict:
    return {
        "age": 35,
        "gender": 1,
        "sleep_hours": 7.0,
        "sleep_quality": 6,
        "stress_level": 7,
        "hydration": 6,
        "exercise": 3,
        "screen_time": 8.0,
        "caffeine_intake": 3,
        "alcohol_intake": 1,
        "weather_changes": 1,
        "menstrual_cycle": 0,
        "dehydration": 0,
        "bright_light": 1,
        "loud_noises": 0,
        "strong_smells": 1,
        "missed_meals": 1,
        "specific_foods": 0,
        "physical_activity": 1,
        "neck_pain": 1,
        "weather_pressure": 1013.25,
        "humidity": 65.0,
        "temperature_change": 5.0,
    }


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "models_loaded" in data


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["mode"] == "prediction-focused"


def test_predict_endpoint(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["success"] is True
    assert "prediction" in data
    assert "risk" in data["prediction"]
    assert "severity" in data["prediction"]
    assert "explanation" in data["prediction"]


def test_predict_validation(client: TestClient, payload: dict) -> None:
    payload["age"] = 120
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
