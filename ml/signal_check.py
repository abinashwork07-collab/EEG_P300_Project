"""
Latest raw EEG recording ko check karta hai: drift, 50 Hz hum, blinks.
Usage:  python ml/signal_check.py
"""
import os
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
GAIN = 49.0
FS = 250.0


def band_rms(x, fs, lo, hi):
    sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return y.std()


def main():
    path = paths.newest_raw_file()
    if not path:
        print("No recording found in data\\")
        return
    d = pd.read_csv(path)
    t = d["perf_counter_ts"].to_numpy()
    v = d["voltage"].to_numpy()
    t = t - t[0]
    dur = t[-1]
    raw_fs = (len(t) - 1) / dur
    print(f"File: {os.path.basename(path)}")
    print(f"Duration {dur:.1f} s, sample rate {raw_fs:.0f} Hz, mean {v.mean():.3f} V")
    if raw_fs < 120:
        print("WARNING: sample rate < 120 Hz (live graph chal raha tha?). "
              "50 Hz check sahi nahi hoga. Env var hata ke NO_PLOT=1 se record karo.")

    tu = np.arange(0, dur, 1 / FS)
    vu = np.interp(tu, t, v)

    uV = lambda x: x / GAIN * 1e6
    p2p = vu.max() - vu.min()
    print(f"\nPeak-to-peak : {p2p*1000:.0f} mV output = {uV(p2p):.0f} uV at input")

    slow = band_rms(vu, FS, 0.1, 1.0) if dur > 12 else float("nan")
    eeg = band_rms(vu, FS, 1.0, 30.0)
    hum = band_rms(vu, FS, 48.0, 52.0)
    print(f"Slow drift  (0.1-1 Hz)  : {uV(slow):7.0f} uV rms at input")
    print(f"EEG/blink   (1-30 Hz)   : {uV(eeg):7.0f} uV rms at input")
    print(f"Mains hum   (48-52 Hz)  : {uV(hum):7.0f} uV rms at input")

    parts = {"drift": slow, "1-30Hz": eeg, "50Hz hum": hum}
    parts = {k: x for k, x in parts.items() if not np.isnan(x)}
    big = max(parts, key=parts.get)
    print(f"\nSabse bada hissa: {big}")

    sos = signal.butter(4, [1.0, 30.0], btype="band", fs=FS, output="sos")
    vf = signal.sosfiltfilt(sos, vu)
    # spikes (blink jaise) dhundo: 1-30 Hz signal me 8 mV se bade, 1 s se door door
    edge = int(1.0 * FS)
    mid = np.abs(vf[edge:-edge])
    pk, _ = signal.find_peaks(mid, height=0.008, distance=int(1.0 * FS))
    times = (pk + edge) / FS
    if len(times):
        txt = ", ".join(f"{x:.1f}s ({mid[k]*1000:.0f} mV)" for x, k in zip(times, pk))
        print(f"\nSpikes > 8 mV : {txt}")
    else:
        print("\nSpikes > 8 mV : koi nahi mila")

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(tu, vu, lw=0.8)
    ax[0].set_ylabel("Raw (V)")
    ax[1].plot(tu, vf * 1000, lw=0.8, color="g")
    ax[1].set_ylabel("1-30 Hz (mV)")
    ax[1].set_xlabel("Time (s)")
    fig.tight_layout()
    out = os.path.join(DATA_DIR, "signal_check.png")
    fig.savefig(out, dpi=130)
    print(f"Saved graph: {out}")
    plt.show()


if __name__ == "__main__":
    main()