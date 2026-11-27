import pytest
import numpy as np

from fastapi.testclient import TestClient
from src.api import app


# ==================== FIXTURE ====================

@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


# ==================== TEST 1 ====================
# Health endpoint

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"
    assert result["model_loaded"] is True


# ==================== TEST 2 ====================
# Model information

def test_model_info(client):

    response = client.get("/model-info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == "DCRNN"
    assert result["num_sensors"] == 207
    assert result["forecast_steps"] == 12
    assert result["interval_minutes"] == 5


# ==================== TEST 3 ====================
# Available demo windows

def test_demo_windows(client):

    response = client.get("/demo/windows")

    assert response.status_code == 200

    result = response.json()

    assert result["total_windows"] == 100
    assert result["available_window_ids"] == list(range(100))


# ==================== TEST 4 ====================
# Demo prediction

def test_demo_prediction(client):

    response = client.get("/demo/predict/0?sensor_id=0")

    assert response.status_code == 200

    result = response.json()

    assert len(result["historical_speeds"]) == 12
    assert len(result["predicted_speeds"]) == 12
    assert len(result["actual_speeds"]) == 12

    assert np.isfinite(result["predicted_speeds"]).all()

    assert result["metrics"]["mae"] >= 0
    assert result["metrics"]["rmse"] >= 0

    assert result["inference_latency_ms"] >= 0


# ==================== TEST 5 ====================
# Invalid window IDs

@pytest.mark.parametrize("window_id", [-1, 100])
def test_invalid_window(client, window_id):

    response = client.get(
        f"/demo/predict/{window_id}"
    )

    assert response.status_code == 404


# ==================== TEST 6 ====================
# Invalid sensor indices

@pytest.mark.parametrize("sensor_id", [-1, 207])
def test_invalid_sensor(client, sensor_id):

    response = client.get(
        f"/demo/predict/0?sensor_id={sensor_id}"
    )

    assert response.status_code == 400


# ==================== TEST 7 ====================
# Custom prediction

def test_custom_prediction(client):

    X = app.state.X_demo

    payload = {
        "observations": X[0].tolist()
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    predictions = np.asarray(
        result["predicted_speeds"]
    )

    assert predictions.shape == (207, 12)
    assert np.isfinite(predictions).all()


# ==================== TEST 8 ====================
# Invalid prediction input

def test_invalid_prediction_input(client):

    payload = {
        "observations": [[[10.0, 0.5]]]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


# ==================== TEST 9 ====================
# Consistency between prediction endpoints

def test_endpoint_consistency(client):

    X = app.state.X_demo

    demo_response = client.get(
        "/demo/predict/0?sensor_id=0"
    )

    custom_response = client.post(
        "/predict",
        json={
            "observations": X[0].tolist()
        }
    )

    assert demo_response.status_code == 200
    assert custom_response.status_code == 200

    demo_prediction = demo_response.json()[
        "predicted_speeds"
    ]

    custom_prediction = custom_response.json()[
        "predicted_speeds"
    ][0]

    np.testing.assert_allclose(
        demo_prediction,
        custom_prediction,
        rtol=1e-4,
        atol=1e-4
    )