"""
ml/live_predict.py
==================
Free mode ke liye: abhi-abhi hui flashes + raw EEG ki file ka tail -> predicted letter.

UI isse call karta hai:
    bundle = live_predict.load_bundle()
    result = live_predict.predict_round(raw_csv_path, events, bundle)
"""

import io
import os
import numpy as np
import pandas as pd
import joblib

import paths
import real_data

MODEL_PATH = os.path.join(paths.PROJECT_DIR, "models", "p300_real.joblib")
ROWS, COLS = 5, 6
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["_"] * 4
GRID = [LETTERS[r * COLS:(r + 1) * COLS] for r in range(ROWS)]
RAW_COLS = ["perf_counter_ts", "wall_time", "sample_number", "adc_value", "voltage"]


def load_bundle(path=MODEL_PATH):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def read_tail(path, max_bytes=3_000_000):
    """Raw CSV ke aakhri hisse ko padho (logger file likh raha hota hai)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - max_bytes))
        data = f.read().decode("utf-8", errors="ignore")
    lines = data.splitlines()
    if size > max_bytes:
        lines = lines[1:]                 # adhoori pehli line hatao
    lines = [ln for ln in lines if ln and not ln.startswith("perf_counter_ts")]
    if len(lines) < 100:
        return None, None
    df = pd.read_csv(io.StringIO("\n".join(lines[:-1])), header=None, names=RAW_COLS,
                     usecols=[0, 4], on_bad_lines="skip")
    df = df.dropna()
    return df["perf_counter_ts"].to_numpy(float), df["voltage"].to_numpy(float)


def predict_round(raw_path, events, bundle):
    """
    events: list of dict(event_type, index, onset_perf_counter) - ek round ki saari flashes.
    Returns dict: letter, row, col, row_scores, col_scores, used, total  (ya None agar data kam).
    """
    if not events:
        return None
    t, v = read_tail(raw_path)
    if t is None:
        return None
    on = np.array([e["onset_perf_counter"] for e in events], float)
    if t[0] > on.min() - 2.0 or t[-1] < on.max() + real_data.EPOCH_SEC:
        return None                        # data abhi poora nahi aaya
    tg, x = real_data.preprocess(t, v)
    feats, ptp = real_data.cut_epochs(tg, x, on)
    ok = real_data.artifact_mask(ptp)
    if ok.sum() < 10:
        return None
    scores = bundle["model"].decision_function(feats[ok])
    rs, cs = np.zeros(ROWS), np.zeros(COLS)
    for e, s in zip([e for e, k in zip(events, ok) if k], scores):
        if e["event_type"] == "row":
            rs[e["index"]] += s
        else:
            cs[e["index"]] += s
    r, c = int(np.argmax(rs)), int(np.argmax(cs))
    return {"letter": GRID[r][c], "row": r, "col": c, "row_scores": rs, "col_scores": cs,
            "used": int(ok.sum()), "total": len(events)}