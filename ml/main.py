"""
ml/main.py
==========
Entry point for the ML part of the project.
Run this to train (if no model exists yet) then run a demo prediction.

Usage:
    python ml/main.py
"""

import os
import train
import predict


def main():
    if not os.path.exists(train.MODEL_PATH):
        print("No existing model found - training a new one...\n")
        train.run_training()
    else:
        print(f"Found existing model at {train.MODEL_PATH}, skipping training.")
        print("(Delete the file in models/ if you want to retrain.)\n")

    print("\nRunning a quick prediction demo...")
    import numpy as np
    demo_X = np.random.randn(3, 4, 100) * 0.5
    preds, probs = predict.predict_epochs(demo_X)
    for i, (p, prob) in enumerate(zip(preds, probs)):
        label = "TARGET" if p == 1 else "Non-target"
        print(f"Epoch {i}: {label}  (P(target)={prob:.3f})")


if __name__ == "__main__":
    main()
