from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from src.cache import PredictionCache

from src.schemas import (
    PredictionRequest,
    PredictionResponse
)
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from time import perf_counter
from src.inference import load_model, predict_traffic


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "demo_windows.npz"


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load model once during startup
    app.state.model = load_model()

    # Load demo dataset once
    with np.load(DATA_PATH, allow_pickle=False) as data:
        app.state.X_demo = data["X"]
        app.state.y_demo = data["y"]

    print("DCRNN model and demo data loaded")
    app.state.prediction_cache = PredictionCache()
    
    sensor_path = BASE_DIR / "data" / "sensors.csv"

    sensors = pd.read_csv(
      sensor_path,
    dtype={"sensor_id": str}
    ).sort_values("sensor_index")

    if sensors["sensor_index"].tolist() != list(range(207)):
       raise ValueError("Invalid sensor mapping")

    if sensors[["latitude", "longitude"]].isna().any().any():
       raise ValueError("Missing sensor coordinates")

    app.state.sensors = sensors.reset_index(drop=True)

    yield

    print("Application shutting down")


app = FastAPI(
    title="Traffic Forecasting API",
    description="Spatiotemporal traffic forecasting using DCRNN",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health(request: Request):

    model = request.app.state.model

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(next(model.parameters()).device)
    }


@app.get("/model-info")
def model_info():

    return {
        "model_name": "DCRNN",
        "dataset": "METR-LA",
        "num_sensors": 207,
        "input_features": 2,
        "history_steps": 12,
        "forecast_steps": 12,
        "interval_minutes": 5,
        "forecast_minutes": 60
    }


@app.get("/demo/predict/{window_id}")
def demo_predict(
    window_id: int,
    request: Request,
    sensor_id: int = 0
):

    model = request.app.state.model
    X = request.app.state.X_demo
    y = request.app.state.y_demo

    cache = request.app.state.prediction_cache

    if not 0 <= window_id < len(X):

        raise HTTPException(
            status_code=404,
            detail="Invalid window ID"
        )

    if not 0 <= sensor_id < X.shape[1]:

        raise HTTPException(
            status_code=400,
            detail="Invalid sensor index"
        )

    # Retrieve cached prediction or run inference
    predictions, cache_hit, latency_ms = (
        cache.get_prediction(
            model,
            X,
            window_id
        )
    )

    historical = X[window_id, sensor_id, :, 0]

    predicted = predictions[0, sensor_id, :]

    actual = y[window_id, sensor_id, :]

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    return {
        "window_id": window_id,
        "sensor_index": sensor_id,

        "historical_minutes": list(range(-55, 1, 5)),
        "forecast_minutes": list(range(5, 61, 5)),

        "historical_speeds": historical.tolist(),
        "predicted_speeds": predicted.tolist(),
        "actual_speeds": actual.tolist(),

        "metrics": {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4)
        },

        "cache_hit": cache_hit,

        "inference_latency_ms": round(
            latency_ms, 4
        )
    }
    
    
    
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    model = request.app.state.model

    try:
        X_input = np.asarray(
            payload.observations,
            dtype=np.float32
        )

        # Add batch dimension
        X_input = np.expand_dims(
            X_input,
            axis=0
        )

        start_time = perf_counter()

        predictions = predict_traffic(
            model,
            X_input
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    return {
        "num_sensors": 207,
        "forecast_steps": 12,
        "interval_minutes": 5,

        "forecast_minutes": list(
            range(5, 61, 5)
        ),

        "predicted_speeds": predictions[0].tolist(),

        "inference_latency_ms": round(
            latency_ms, 2
        )
    }
    
@app.get("/cache/stats")
def cache_stats(request: Request):

    cache = request.app.state.prediction_cache

    return cache.get_stats()    


# ==================== SENSOR METADATA ====================

@app.get("/sensors")
def get_sensors(request: Request):

    sensors = request.app.state.sensors

    return {
        "total_sensors": len(sensors),
        "sensors": sensors.to_dict(orient="records")
    }


# ==================== NETWORK FORECAST ====================

@app.get("/demo/network/{window_id}")
def network_forecast(
    window_id: int,
    request: Request,
    horizon: int = 12
):

    model = request.app.state.model
    X = request.app.state.X_demo
    y = request.app.state.y_demo

    sensors = request.app.state.sensors.copy()

    cache = request.app.state.prediction_cache

    if not 0 <= window_id < len(X):

        raise HTTPException(
            status_code=404,
            detail="Invalid window ID"
        )

    if not 1 <= horizon <= 12:

        raise HTTPException(
            status_code=400,
            detail="Horizon must be between 1 and 12"
        )

    predictions, cache_hit, latency_ms = (
        cache.get_prediction(
            model,
            X,
            window_id
        )
    )

    # Most recent observed speed
    sensors["current_speed"] = (
        X[window_id, :, -1, 0]
    )

    # Selected forecast horizon
    sensors["predicted_speed"] = (
        predictions[0, :, horizon - 1]
    )

    sensors["actual_speed"] = (
        y[window_id, :, horizon - 1]
    )

    sensors["speed_change"] = (
        sensors["predicted_speed"]
        - sensors["current_speed"]
    )

    return {
        "window_id": window_id,
        "forecast_minutes": horizon * 5,
        "cache_hit": cache_hit,
        "prediction_processing_ms": round(
            latency_ms, 4
        ),
        "sensors": sensors.to_dict(orient="records")
    }
    
@app.get("/demo/windows")
def demo_windows(request: Request):

    X = request.app.state.X_demo

    return {
        "total_windows": len(X),
        "available_window_ids": list(range(len(X)))
    }