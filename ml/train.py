"""
ml/train.py
===========
Training pipeline for the P300 classifier.

IMPORTANT: create_dataset() below is DUMMY / SIMULATED data.
It exists only to prove the ML pipeline works end-to-end before
real EEG data is available from the hardware.

Once you have real recordings:
  - Replace create_dataset() with a loader that reads
    data/p300_events_*.csv (from the UI) + your recorded EEG signal,
    cuts an epoch [-200ms, +800ms] around each 'onset_perf_counter',
    and uses the CSV's 'is_target' column as the label y.
"""

import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# CONFIGURATION
# ============================================================

N_SAMPLES = 1000
N_CHANNELS = 4
N_TIMEPOINTS = 100
RANDOM_SEED = 42

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "p300_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "p300_scaler.joblib")

np.random.seed(RANDOM_SEED)


# ============================================================
# 1. DATASET  --  DUMMY DATA, replace later with real EEG loader
# ============================================================

def create_dataset():
    """*** SIMULATED DATA ONLY - NOT REAL EEG *** """
    X = np.random.randn(N_SAMPLES, N_CHANNELS, N_TIMEPOINTS) * 0.5
    y = np.random.randint(0, 2, N_SAMPLES)

    # fake P300 bump ~300-600ms window on target trials
    p300_start, p300_end = 35, 60
    for i in range(N_SAMPLES):
        if y[i] == 1:
            X[i, :, p300_start:p300_end] += 1.5

    return X, y


def load_real_dataset():
    """TODO: implement once hardware recordings + CSV logs exist.
    Should read data/p300_events_*.csv for labels/timestamps and the
    corresponding EEG recording file, then return (X, y) with the
    same shape convention as create_dataset(): X = (n_epochs, n_channels, n_timepoints).
    """
    raise NotImplementedError("Real data loader not implemented yet - using create_dataset() for now.")


# ============================================================
# 2. PREPROCESSING
# ============================================================

def preprocess(X):
    """channels x time -> flat feature vector per epoch."""
    return X.reshape(X.shape[0], -1)


# ============================================================
# 3. TRAIN + SAVE
# ============================================================

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n==============================")
    print("P300 ML MODEL RESULT")
    print("==============================")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["Non-Target", "Target"]))

    return model, scaler


def save_model(model, scaler):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")
    print(f"Scaler saved -> {SCALER_PATH}")


def run_training():
    print("Creating dataset (DUMMY DATA - replace with real EEG later)...")
    X, y = create_dataset()
    print("EEG data shape:", X.shape, "| Labels shape:", y.shape)

    print("\nPreprocessing...")
    X_processed = preprocess(X)
    print("Processed data shape:", X_processed.shape)

    print("\nTraining classifier...")
    model, scaler = train_model(X_processed, y)

    save_model(model, scaler)
    return model, scaler


if __name__ == "__main__":
    run_training()
