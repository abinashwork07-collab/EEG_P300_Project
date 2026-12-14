r"""
ml/train_real.py
================
Asli calibration data (data/sessions/*) se P300 model train karta hai.

Chalao:   python ml\train_real.py                 (saare ACHHE sessions)
          python ml\train_real.py --latest        (sirf sabse naya session)
          python ml\train_real.py --session ID..  (sirf ye session(s))
          python ml\train_real.py --no-gate       (shor wale sessions bhi jodo)
          python ml\train_real.py --legacy        (purane data\ wale sessions bhi)
          python ml\train_real.py --calib-only    (free-mode ka data train me na lo)

Kya karta hai:
  1. Saare achhe sessions ke epochs jodta hai (kharab/shor wale sessions khud hat jaate hain)
  2. Shrinkage-LDA train karta hai (chhote data ke liye sabse safe)
  3. Cross-validation (har letter alag chhod ke test) -> AUC + letter accuracy
  4. models/p300_real.joblib me save karta hai (free mode isi ko use karta hai)
  5. models/train_history.csv me ek line jodta hai -> dikhta hai ki model behtar ho raha hai ya nahi
"""

import os
import sys
import shutil
import csv
from datetime import datetime
import numpy as np
import joblib
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

import paths
import real_data

MODEL_PATH = os.path.join(paths.PROJECT_DIR, "models", "p300_real.joblib")
PREV_PATH = os.path.join(paths.PROJECT_DIR, "models", "p300_real_prev.joblib")
HISTORY_PATH = os.path.join(paths.PROJECT_DIR, "models", "train_history.csv")
ROWS, COLS = 5, 6
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["_"] * 4
GRID = [LETTERS[r * COLS:(r + 1) * COLS] for r in range(ROWS)]


def new_lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def letter_from_scores(etypes, idxs, scores):
    """etypes ("row"/"col") + idxs har epoch ka; scores: decision score."""
    rs = np.zeros(ROWS)
    cs = np.zeros(COLS)
    for etype, idx, s in zip(etypes, idxs, scores):
        if etype == "row":
            rs[idx] += s
        else:
            cs[idx] += s
    return GRID[int(np.argmax(rs))][int(np.argmax(cs))]


def cross_validate(meta, X, y):
    groups = meta["trial_id"].to_numpy()
    k = min(5, len(np.unique(groups)))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = new_lda().fit(X[tr], y[tr])
        oof[te] = m.decision_function(X[te])
    auc = roc_auc_score(y, oof)
    thr = np.quantile(oof, 1 - y.mean())          # utne hi epochs "target" maano jitne asal me hain
    bacc = balanced_accuracy_score(y, (oof >= thr).astype(int))
    hits, tot = 0, 0
    for trial, idx in meta.groupby("trial_id").indices.items():
        sub = meta.iloc[idx]
        tgt = sub["target"].iloc[0]
        pred = letter_from_scores(sub["event_type"].to_numpy(), sub["index"].to_numpy(), oof[idx])
        hits += int(pred == tgt)
        tot += 1
    return auc, bacc, hits, tot, k


def append_history(used, n_ep, n_t, auc, bacc, hits, tot, verdict):
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    new = not os.path.exists(HISTORY_PATH)
    with open(HISTORY_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "n_sessions", "n_epochs", "n_target", "auc",
                        "balanced_acc", "letters_ok", "letters_total", "verdict"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), len(used), n_ep, n_t,
                    f"{auc:.3f}", f"{bacc:.3f}", hits, tot, verdict])


def show_history(n=8):
    if not os.path.exists(HISTORY_PATH):
        return
    with open(HISTORY_PATH) as f:
        rows = list(csv.reader(f))[1:][-n:]
    if len(rows) < 2:
        return
    print("\nPichli trainings (model sudhar raha hai ya nahi):")
    print("  time              sessions  target  AUC    letters")
    for r in rows:
        print(f"  {r[0]}   {r[1]:>3}      {r[3]:>5}   {r[4]}  {r[6]}/{r[7]}")


def main():
    print("=" * 60)
    print("P300 MODEL TRAINING (asli EEG data)")
    print("=" * 60)
    args = sys.argv[1:]
    only = None
    if "--latest" in args:
        sess = real_data.list_sessions("--legacy" in args)
        only = sess[-1:] if sess else None
    elif "--session" in args:
        only = [a for a in args if not a.startswith("--")]
    gate = "--no-gate" not in args
    if "--calib-only" in args:
        real_data.INCLUDE_FREE = False
    print("\nSessions padh raha hoon..." + (f"  (sirf: {', '.join(only)})" if only else ""))
    meta, X, used, _ = real_data.load_all(only, gate=gate, legacy="--legacy" in args)
    if meta is None:
        print("\nKoi achha calibration data nahi mila.")
        print("Pehle python main.py chalao, UI me 'Calibration - ALL letters' chalao.")
        return
    y = meta["is_target"].to_numpy()
    n_t, n_n = int(y.sum()), int((1 - y).sum())
    print(f"\nIstemal hue {len(used)} session(s): {', '.join(used)}")
    print(f"Kul: {len(y)} epochs  ({n_t} target, {n_n} non-target)")
    print(f"Alag-alag target letters: {meta['target'].nunique()}   Trials: {meta['trial_id'].nunique()}")
    if n_t < 40 or meta["trial_id"].nunique() < 3:
        print("\nData bahut kam hai (kam se kam 3 trials / 40 target epochs chahiye). "
              "Pehle poora calibration chalao.")
        return

    auc, bacc, hits, tot, k = cross_validate(meta, X, y)
    chance = 1.0 / 30
    print(f"\nCross-validation ({k}-fold, har letter alag se test hua):")
    print(f"  AUC (target vs non-target) : {auc:.3f}   (0.50 = sirf shor, 1.00 = perfect)")
    print(f"  Balanced accuracy          : {bacc:.3f}")
    print(f"  Letter sahi pehchane       : {hits} / {tot}  = {100 * hits / tot:.0f}%"
          f"   (sirf andaaza lagao to ~{100 * chance:.0f}%)")

    if auc < 0.56:
        verdict = "WEAK"
        print("\nNATIJA: Model abhi P300 pakad NAHI raha (AUC ~0.5). Free mode ke letters")
        print("  lagbhag random honge. Aur calibration karo (sessions jodte jao), contact/gel")
        print("  aur relaxed posture ka dhyan rakho, phir dobara train karo.")
    elif auc < 0.65:
        verdict = "OK"
        print("\nNATIJA: Thoda P300 signal pakad me aa raha hai. Free mode me zyada sequences")
        print("  (12-15) rakho to letters kaafi baar sahi aayenge.")
    else:
        verdict = "GOOD"
        print("\nNATIJA: Achha! Model P300 pehchaan raha hai.")

    final = new_lda().fit(X, y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if os.path.exists(MODEL_PATH):
        shutil.copyfile(MODEL_PATH, PREV_PATH)           # purana model backup
    joblib.dump({
        "model": final, "cv_auc": float(auc), "verdict": verdict,
        "letter_acc": hits / tot, "n_epochs": int(len(y)), "sessions": used,
        "gain": real_data.GAIN, "band": real_data.BAND,
    }, MODEL_PATH)
    append_history(used, len(y), n_t, auc, bacc, hits, tot, verdict)
    show_history()
    print(f"\nModel saved: {MODEL_PATH}   (purana: p300_real_prev.joblib)")
    print("Ab free mode: python main.py -> UI me '2) Free Spell' -> START")


if __name__ == "__main__":
    main()