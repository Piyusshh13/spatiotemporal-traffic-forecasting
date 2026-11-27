import pytest
import numpy as np

from fastapi.testclient import TestClient
from src.api import app


@pytest.fixture
def client():

    with TestClient(app) as test_client:
        yield test_client


# ==================== CACHE MISS ====================

def test_cache_miss(client):

    response = client.get(
        "/demo/predict/0?sensor_id=0"
    )

    assert response.status_code == 200
    assert response.json()["cache_hit"] is False


# ==================== CACHE HIT ====================

def test_cache_hit(client):

    first = client.get(
        "/demo/predict/0?sensor_id=0"
    )

    second = client.get(
        "/demo/predict/0?sensor_id=10"
    )

    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True


# ==================== PREDICTION CONSISTENCY ====================

def test_cached_prediction_consistency(client):

    first = client.get(
        "/demo/predict/0?sensor_id=0"
    ).json()

    second = client.get(
        "/demo/predict/0?sensor_id=0"
    ).json()

    np.testing.assert_allclose(
        first["predicted_speeds"],
        second["predicted_speeds"]
    )


# ==================== DIFFERENT WINDOWS ====================

def test_different_windows(client):

    first = client.get(
        "/demo/predict/0"
    ).json()

    second = client.get(
        "/demo/predict/1"
    ).json()

    assert first["cache_hit"] is False
    assert second["cache_hit"] is False


# ==================== CACHE STATISTICS ====================

def test_cache_stats(client):

    client.get("/demo/predict/0?sensor_id=0")
    client.get("/demo/predict/0?sensor_id=10")
    client.get("/demo/predict/0?sensor_id=20")

    response = client.get("/cache/stats")

    assert response.status_code == 200

    stats = response.json()

    assert stats["cached_windows"] == 1
    assert stats["cache_hits"] == 2
    assert stats["cache_misses"] == 1
    assert stats["total_requests"] == 3


# ==================== INVALID REQUEST ====================

def test_invalid_request_not_cached(client):

    response = client.get("/demo/predict/100")

    assert response.status_code == 404

    stats = client.get("/cache/stats").json()

    assert stats["cached_windows"] == 0
    assert stats["total_requests"] == 0