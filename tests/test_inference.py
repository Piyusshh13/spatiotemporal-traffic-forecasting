import numpy as np
import pytest
from src.inference import load_model, predict_traffic


def test_local_prediction():

    # Load trained model
    model = load_model()

    # Load historical demo data
    with np.load("data/demo_windows.npz") as data:
        X = data["X"]
        y = data["y"]

    # Select one historical window
    sample_input = X[:1]
    actual = y[:1]

    # Generate prediction
    prediction = predict_traffic(model, sample_input)

    print("Input shape:", sample_input.shape)
    print("Prediction shape:", prediction.shape)
    print("Actual shape:", actual.shape)

    # Verify output
    assert prediction.shape == (1, 207, 12)
    assert np.isfinite(prediction).all()

    # Calculate sample MAE
    mae = np.mean(np.abs(actual - prediction))

    print("Sample MAE:", mae)
    print("Inference test passed")



def test_batch_prediction():

    model = load_model()

    with np.load("data/demo_windows.npz") as data:
        X = data["X"]
        y = data["y"]

    predictions = predict_traffic(
        model,
        X,
        batch_size=16
    )

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()

    mae = np.mean(np.abs(y - predictions))
    rmse = np.sqrt(np.mean((y - predictions) ** 2))

    print("Total windows:", len(X))
    print("Input shape:", X.shape)
    print("Prediction shape:", predictions.shape)
    print("Demo MAE:", mae)
    print("Demo RMSE:", rmse)

    print("Batch inference test passed")
    
if __name__ == "__main__":
    test_local_prediction()
    test_batch_prediction()
    
    
@pytest.mark.parametrize("shape", [
    (1, 100, 12, 2),
    (1, 207, 6, 2),
    (1, 207, 12, 3),
    (207, 12, 2)
])
def test_invalid_input_shape(shape):

    model = load_model()

    X = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError):
        predict_traffic(model, X)
        
def test_empty_input():

    model = load_model()

    X = np.empty(
        (0, 207, 12, 2),
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        predict_traffic(model, X)
        
@pytest.mark.parametrize("invalid_value", [
    np.nan,
    np.inf,
    -np.inf
])
def test_invalid_values(invalid_value):

    model = load_model()

    X = np.zeros(
        (1, 207, 12, 2),
        dtype=np.float32
    )

    X[0, 0, 0, 0] = invalid_value

    with pytest.raises(ValueError):
        predict_traffic(model, X)
        
        
@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(batch_size):

    model = load_model()

    X = np.zeros(
        (1, 207, 12, 2),
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        predict_traffic(
            model,
            X,
            batch_size=batch_size
        )
        
def test_prediction_consistency():

    model = load_model()

    with np.load("data/demo_windows.npz") as data:
        X = data["X"][:4]

    single_prediction = predict_traffic(
        model,
        X[:1]
    )

    batch_prediction = predict_traffic(
        model,
        X,
        batch_size=4
    )

    np.testing.assert_allclose(
        single_prediction[0],
        batch_prediction[0],
        rtol=1e-4,
        atol=1e-4
    )