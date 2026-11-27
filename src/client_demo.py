import requests
import numpy as np


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "demo_windows.npz"

with np.load(DATA_PATH, allow_pickle=False) as data:
    X = data["X"]

# Select one historical window
observations = X[0].tolist()

payload = {
    "observations": observations
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload,
    timeout=60
)

print("Status code:", response.status_code)

response.raise_for_status()

result = response.json()

predictions = np.asarray(
    result["predicted_speeds"]
)

print("Prediction shape:", predictions.shape)

print(
    "Inference latency:",
    result["inference_latency_ms"],
    "ms"
)

print("Sensor 0 forecast:")
print(predictions[0])