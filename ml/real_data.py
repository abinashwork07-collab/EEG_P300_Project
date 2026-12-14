"""
ml/real_data.py
===============
Asli EEG (raw CSV) + UI events -> P300 epochs/features.

Training (train_real.py), cumulative graph (erp_all.py) aur free-mode live
prediction (live_predict.py) SAB yehi functions use karte hain, taaki har jagah
bilkul same processing ho.

Processing:
  raw (perf_counter_ts, voltage) -> pehla 1 s hatao (startup spike)
  -> uniform 250 Hz -> band-pass 0.5-15 Hz -> /GAIN -> microvolt
  -> har flash ke baad 0..0.8 s ka epoch -> baseline (pehle 100 ms) hatao
  -> 25 Hz par average (20 features)

Quality gate: jis session ka (robust) shor QUALITY_MAX_UV se zyada ho, wo
train / graph me automatically shamil nahi hota (kharab recording model ko bigaadti hai).
"""

import os
import numpy as np
import pandas as pd
from scipy import signal

import paths

GAIN = float(os.environ.get("P300_GAIN", "49"))   # AD620 gain (measured)
FS = 250.0
BAND = (0.5, 15.0)
EPOCH_SEC = 0.8
BASELINE_SEC = 0.1
BIN = 10                      # 250 Hz / 10 = 25 Hz  ->  20 features
N_FEAT = int(EPOCH_SEC * FS) // BIN
REJECT_FACTOR = 3.0           # peak-to-peak > 3x median -> artifact (blink)
SKIP_START_SEC = 1.0          # recording ke pehle 1 s me startup spike hota hai
QUALITY_MAX_UV = float(os.environ.get("P300_QUALITY_MAX_UV", "80"))
INCLUDE_FREE = True            # False = free-mode ka data train/graph me na lo (--calib-only)


def preprocess(t, v):
    """t (s, perf_counter), v (volt) -> (t_uniform, x_uV band-passed)."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, v = t[keep], v[keep]
    tg = np.arange(t[0], t[-1], 1.0 / FS)
    x = np.interp(tg, t, v)
    sos = signal.butter(4, BAND, btype="band", fs=FS, output="sos")
    x = signal.sosfiltfilt(sos, x - x.mean()) / GAIN * 1e6
    return tg, x


def robust_noise_uv(x):
    """Spikes ko ignore karne wala shor (uV): 1.4826 * MAD."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def cut_epochs(tg, x, onsets, epoch_sec=EPOCH_SEC, feature=True):
    """Har onset ke liye epoch.
    feature=True : (n, N_FEAT) 25 Hz features + ptp;
    feature=False: (n, samples) poora epoch (graph ke liye) + ptp.
    Jahan data poora nahi, wahan NaN."""
    n = int(epoch_sec * FS)
    nb = int(BASELINE_SEC * FS)
    width = N_FEAT if feature else n
    out = np.full((len(onsets), width), np.nan)
    ptp = np.full(len(onsets), np.nan)
    for k, on in enumerate(onsets):
        i0 = int(round((on - tg[0]) * FS))
        if i0 < 0 or i0 + n > len(x):
            continue
        seg = x[i0:i0 + n]
        seg = seg - seg[:nb].mean()
        ptp[k] = np.ptp(seg)
        if feature:
            nfe = int(EPOCH_SEC * FS) // BIN
            out[k] = seg[:nfe * BIN].reshape(nfe, BIN).mean(axis=1)
        else:
            out[k] = seg
    return out, ptp


def artifact_mask(ptp, factor=REJECT_FACTOR):
    """True = epoch theek hai."""
    ok = np.isfinite(ptp)
    if ok.sum() == 0:
        return ok
    med = np.median(ptp[ok])
    return ok & (ptp <= factor * med)


def load_session(sid, want_full_epochs=False):
    """Ek session ke saare calibration epochs.
    Returns (meta DataFrame, features, info dict) ya (None, None, info).
    info: quality (uV), n_events; want_full_epochs=True par 'full' (n,250) 1 s epochs bhi."""
    info = {"quality": None}
    ev_files = paths.event_files(sid)
    raw_path = paths.raw_file(sid)
    if not ev_files or not os.path.exists(raw_path):
        return None, None, info
    ev = pd.concat([pd.read_csv(f) for f in ev_files], ignore_index=True)
    # calibration + free mode (free me bhi intended letter se labels bante hain)
    ev = ev[ev["mode"].isin(["calibration", "free"] if INCLUDE_FREE else ["calibration"])]
    ev = ev[pd.to_numeric(ev["is_target"], errors="coerce").notna()].copy()
    if ev.empty:
        return None, None, info
    ev["is_target"] = ev["is_target"].astype(int)
    raw = pd.read_csv(raw_path)
    if len(raw) < 500:
        return None, None, info
    t = raw["perf_counter_ts"].to_numpy()
    v = raw["voltage"].to_numpy()
    keep = t >= t[0] + SKIP_START_SEC
    tg, x = preprocess(t[keep], v[keep])
    info["quality"] = robust_noise_uv(x)
    feats, ptp = cut_epochs(tg, x, ev["onset_perf_counter"].to_numpy())
    ok = artifact_mask(ptp)
    ev = ev.reset_index(drop=True)
    ev["session"] = sid
    if want_full_epochs:
        full, _ = cut_epochs(tg, x, ev["onset_perf_counter"].to_numpy(), epoch_sec=1.0, feature=False)
        info["full"] = full[ok]
    return ev[ok].reset_index(drop=True), feats[ok], info


def list_sessions(legacy=False):
    """Sessions jinke paas raw + events dono hain. legacy=False: sirf data/sessions/* (naya layout)."""
    sids = set()
    for f in paths.all_raw_files():
        in_sessions = os.path.abspath(f).startswith(os.path.abspath(paths.SESSIONS_DIR))
        if not legacy and not in_sessions:
            continue
        sid = paths.sid_from_raw(f)
        if paths.event_files(sid):
            sids.add(sid)
    return sorted(sids)


def load_all(only=None, gate=True, legacy=False, want_full_epochs=False, verbose=True):
    """Saare (achhe) sessions jodo.
    only  : session id ki list (None = sab)
    gate  : True = shor wale sessions hata do
    Returns (meta, X, used_sessions, infos)   (meta None agar kuch nahi mila)"""
    metas, feats, used, infos = [], [], [], {}
    for sid in list_sessions(legacy):
        if only is not None and sid not in only:
            continue
        m, f, info = load_session(sid, want_full_epochs)
        if m is None:
            continue
        q = info["quality"]
        tag = ""
        if gate and only is None and q is not None and q > QUALITY_MAX_UV:
            tag = f"  -> HATA DIYA (shor {q:.0f} uV > {QUALITY_MAX_UV:.0f} uV)"
        if verbose:
            print(f"  session {sid}: {len(m)} epochs ({int(m['is_target'].sum())} target), "
                  f"{m['trial_id'].nunique()} trial(s), shor {q:.0f} uV{tag}")
        if tag:
            continue
        metas.append(m)
        feats.append(f)
        used.append(sid)
        infos[sid] = info
    if not metas:
        return None, None, [], {}
    return pd.concat(metas, ignore_index=True), np.vstack(feats), used, infos