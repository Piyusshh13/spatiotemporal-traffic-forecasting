from pathlib import Path

import torch
import numpy as np

from src.model import DCRNN


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "artifacts" / "dcrnn_metr_la_final.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    config = checkpoint["model_config"]
    norm = checkpoint["normalization"]
    state = checkpoint["model_state_dict"]

    # Recover graph matrices from registered buffers
    P_forward = state["encoder.gate_conv.support_0"]
    P_backward = state["encoder.gate_conv.support_2"]

    # Reconstruct model architecture
    model = DCRNN(
        P_forward=P_forward,
        P_backward=P_backward,
        input_mean=norm["input_mean"],
        input_std=norm["input_std"],
        target_mean=norm["target_mean"],
        target_std=norm["target_std"],
        hidden_dim=config["hidden_dim"],
        output_steps=config["output_steps"]
    )

    # Restore trained parameters and buffers
    model.load_state_dict(state, strict=True)

    model = model.to(DEVICE)
    model.eval()

    return model


@torch.inference_mode()
def predict_traffic(model, X_raw, batch_size=32):

    X_raw = np.asarray(X_raw, dtype=np.float32)

    # Validate input shape
    if X_raw.ndim != 4 or X_raw.shape[1:] != (207, 12, 2):
        raise ValueError(
            "Expected input shape: (batch, 207, 12, 2)"
        )

    if len(X_raw) == 0:
        raise ValueError("Input batch cannot be empty")

    if not np.isfinite(X_raw).all():
        raise ValueError("Input contains NaN or infinity")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    model.eval()

    device = next(model.parameters()).device

    predictions = []

    for start in range(0, len(X_raw), batch_size):

        xb = torch.from_numpy(
            X_raw[start:start + batch_size]
        ).to(device)

        # Generate normalized predictions
        pred_norm = model(xb)

        # Convert predictions back to original speed scale
        pred = (
            pred_norm * model.target_std
            + model.target_mean
        )

        predictions.append(pred.cpu().numpy())

    return np.concatenate(predictions, axis=0)