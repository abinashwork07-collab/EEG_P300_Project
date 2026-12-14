"""
ml/predict.py
=============
P300 classifier prediction + test.

1. Loads trained model + scaler.
2. Predicts Target / Non-target.
3. Runs a test using simulated normal EEG and simulated P300-like EEG.
"""

import os
import numpy as np
import joblib

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "p300_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "p300_scaler.joblib")


def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        raise FileNotFoundError("No trained model found. Run: python ml/train.py")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_epochs(X, model=None, scaler=None):
    """
    X shape: (n_epochs, n_channels, n_timepoints)
    Returns: predictions (1 = Target, 0 = Non-target), probabilities P(target)
    """
    if model is None or scaler is None:
        model, scaler = load_model()

    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError("EEG data must have shape (n_epochs, n_channels, n_timepoints)")

    X_flat = X.reshape(X.shape[0], -1)
    X_scaled = scaler.transform(X_flat)

    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)[:, 1]
    return predictions, probabilities


def create_test_data():
    np.random.seed(123)
    normal_epoch = np.random.randn(4, 100) * 0.5
    target_epoch = np.random.randn(4, 100) * 0.5
    target_epoch[:, 35:60] += 1.5   # same artificial P300 region used in training
    return np.array([normal_epoch, target_epoch])


def run_test():
    print("\n==============================")
    print("P300 PREDICTION TEST")
    print("==============================")
    model, scaler = load_model()
    X_test = create_test_data()
    predictions, probabilities = predict_epochs(X_test, model, scaler)

    for i, name in enumerate(["Normal EEG", "P300-like EEG"]):
        label = "TARGET" if predictions[i] == 1 else "NON-TARGET"
        print(f"\nEpoch {i} -> {name}")
        print(f"Prediction: {label}")
        print(f"P(target): {probabilities[i]:.3f}")


if __name__ == "__main__":
    run_test()
