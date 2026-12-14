"""
P300 vs NON-P300 average graph from a recorded session.
Usage:  python ml/erp_plot.py [session_id] [--no-reject]   (default: newest session)
        --no-reject keeps blink epochs (for the deliberate-blink timing check)
Needs a CALIBRATION run (known target) so flashes are labelled.

Steps: raw EEG -> uniform 250 Hz -> band-pass 0.5-15 Hz -> cut 1 s epochs after
each flash -> drop artifact epochs (blinks/movement) -> average target vs
non-target -> plot in microvolts at the electrodes.
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import paths
PROJECT_DIR = paths.PROJECT_DIR
DATA_DIR = paths.DATA_DIR
GAIN = 49.0              # AD620 gain (measured)
FS = 250.0               # common sample rate for analysis
EPOCH_SEC = 1.0          # 0 .. 1 s after flash onset
BASELINE_SEC = 0.1       # remove mean of first 100 ms of each epoch
BAND = (0.5, 15.0)       # P300 lives here
REJECT_FACTOR = 3.0      # drop epochs whose peak-to-peak > 3x the median


def newest_session():
    f = paths.newest_raw_file()
    return paths.sid_from_raw(f) if f else None


def load_events(sid):
    parts = [pd.read_csv(f) for f in paths.event_files(sid)]
    if not parts:
        return None
    ev = pd.concat(parts, ignore_index=True)
    ev = ev[pd.to_numeric(ev["is_target"], errors="coerce").notna()]
    ev["is_target"] = ev["is_target"].astype(int)
    return ev


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_reject = "--no-reject" in sys.argv
    sid = args[0] if args else newest_session()
    if sid is None:
        print("No EEG raw file found in data\\ . Run main.py first.")
        return
    raw = pd.read_csv(paths.raw_file(sid))
    ev = load_events(sid)
    if ev is None or ev.empty:
        print(f"Session {sid}: no labelled flashes. Use 'Calibration (known target)' "
              "mode and press START at least once.")
        return

    t = raw["perf_counter_ts"].to_numpy()
    v = raw["voltage"].to_numpy()
    t0 = t[0]
    tu = np.arange(t0, t[-1], 1.0 / FS)
    vu = np.interp(tu, t, v)
    sos = signal.butter(4, BAND, btype="band", fs=FS, output="sos")
    vf = signal.sosfiltfilt(sos, vu) / GAIN * 1e6          # microvolts at electrodes
    _seg = vf[int(3 * FS):] if len(vf) > int(6 * FS) else vf
    noise_uv = float(1.4826 * np.median(np.abs(_seg - np.median(_seg))))   # robust shor (uV)
    noisy = noise_uv > 80
    if noisy:
        print(f"WARNING: is session ka shor {noise_uv:.0f} uV hai (limit 80). "
              "Neeche ka graph/peak BHAROSE LAYAK NAHI - shor hai, P300 nahi.")

    n = int(EPOCH_SEC * FS)
    nb = int(BASELINE_SEC * FS)
    epochs, labels = [], []
    for onset, lab in zip(ev["onset_perf_counter"], ev["is_target"]):
        i = int(round((onset - t0) * FS))
        if i < 0 or i + n > len(vf):
            continue
        e = vf[i:i + n]
        epochs.append(e - e[:nb].mean())
        labels.append(lab)
    if not epochs:
        print("No flashes fall inside the EEG recording (timing mismatch?).")
        return
    epochs = np.array(epochs)
    labels = np.array(labels)

    p2p = np.ptp(epochs, axis=1)
    keep = np.ones(len(p2p), bool) if no_reject else p2p <= REJECT_FACTOR * np.median(p2p)
    print(f"Session {sid}: {len(epochs)} epochs, {int((~keep).sum())} dropped as artifacts")
    tg = epochs[keep & (labels == 1)]
    nt = epochs[keep & (labels == 0)]
    print(f"Kept: {len(tg)} target, {len(nt)} non-target")
    if len(tg) < 2 or len(nt) < 2:
        print("Not enough epochs - run more calibration trials (START again).")
        return

    x = np.arange(n) / FS
    m_t, m_n = tg.mean(axis=0), nt.mean(axis=0)
    se_t = tg.std(axis=0) / np.sqrt(len(tg))
    se_n = nt.std(axis=0) / np.sqrt(len(nt))
    diff = m_t - m_n
    w = (x >= 0.25) & (x <= 0.55)
    k = np.argmax(diff[w])
    print(f"P300 minus non-P300 peak: {diff[w][k]:.1f} uV at {x[w][k]*1000:.0f} ms "
          f"(noise level of the average ~ {np.sqrt(se_t.mean()**2 + se_n.mean()**2):.1f} uV)")

    plt.figure("P300 vs NON-P300", figsize=(8, 6))
    plt.fill_between(x, m_t - se_t, m_t + se_t, color="g", alpha=0.15)
    plt.fill_between(x, m_n - se_n, m_n + se_n, color="r", alpha=0.15)
    plt.plot(x, m_t, "g-", lw=3, label=f"P300 (n={len(tg)})")
    plt.plot(x, m_n, "r--", lw=2.5, label=f"NON-P300 (n={len(nt)})")
    plt.axhline(0, color="k", lw=1)
    plt.axvline(0.2, color="gray", lw=1)
    # P300 peak point: 250-550 ms ke andar target - non-target ka sabse bada difference
    t_pk = x[w][k]
    ip = int(np.where(w)[0][k])
    plt.axvspan(0.25, 0.55, color="gold", alpha=0.12)
    plt.axvline(t_pk, color="royalblue", ls=":", lw=2)
    plt.plot([t_pk], [m_t[ip]], "o", color="darkgreen", ms=10, zorder=5)
    plt.annotate(f"P300 peak\n{t_pk * 1000:.0f} ms\n+{diff[w][k]:.1f} uV vs non-target",
                 xy=(t_pk, m_t[ip]), xytext=(t_pk + 0.12, m_t[ip] + 0.15 * (m_t.max() - m_t.min() + 1e-9)),
                 arrowprops=dict(arrowstyle="->", color="royalblue"),
                 fontsize=11, fontweight="bold", color="royalblue",
                 bbox=dict(boxstyle="round", fc="white", ec="royalblue", alpha=0.9))
    if noisy:
        plt.title(f"NOISY SESSION (shor {noise_uv:.0f} uV) - ye graph bharose layak nahi",
                  fontsize=15, fontweight="bold", color="red")
    else:
        plt.title("P300 vs NON-P300", fontsize=16, fontweight="bold")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (uV at electrodes)")
    plt.xlim(0, 1)
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    out = os.path.join(paths.session_folder(sid), f"erp_plot_{sid}.png")
    plt.savefig(out, dpi=150)
    print(f"Saved graph: {out}")
    plt.show()


if __name__ == "__main__":
    main()