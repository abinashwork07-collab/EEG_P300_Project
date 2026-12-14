r"""
ml/free_plot.py
===============
Free mode ka graph: har round me jo letter model ne PICK kiya, uska peak point + letter.

Chalao:   python ml\free_plot.py                (sabse naya session jisme free mode chala)
          python ml\free_plot.py <session_id>
          python ml\free_plot.py --no-show      (sirf image save)

Graph:
  Upar  : sab rounds ek hi graph me - har round ki curve (picked letter ki flashes minus baaki flashes),
          uska peak point (250-550 ms) aur peak par picked letter likha hua.
  Neeche: har round alag chhota graph (picked vs baaki), peak aur letter ke saath.

NOTE: letter model ne khud chuna hai, isliye "picked" flashes me thoda difference shor se bhi aa jaata hai
(circular). Ye graph batata hai ki model ne kya chuna aur kahan peak mila - P300 ka asli saboot jama
calibration graph (erp_all.py) aur train ka cross-validation hai.
"""

import glob
import os
import sys
import numpy as np
import pandas as pd

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
else:
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import paths
import real_data

WIN = (0.25, 0.55)
EPOCH_SEC = 1.0
FS = real_data.FS
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def newest_free_session():
    files = glob.glob(os.path.join(paths.SESSIONS_DIR, "*", "free_predictions_*.csv"))
    if not files:
        return None
    f = max(files, key=os.path.getmtime)
    return os.path.basename(f)[len("free_predictions_"):-4]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sid = args[0] if args else newest_free_session()
    if sid is None:
        print("Koi free-mode session nahi mila. Pehle python main.py -> '2) Free Spell' chalao.")
        return
    folder = paths.session_folder(sid)
    pred_path = os.path.join(folder, f"free_predictions_{sid}.csv")
    if not os.path.exists(pred_path):
        print(f"Is session me free mode ki predictions nahi hain: {pred_path}")
        return
    pred = pd.read_csv(pred_path)
    if pred.empty:
        print("Predictions file khali hai.")
        return

    raw = pd.read_csv(paths.raw_file(sid), usecols=["perf_counter_ts", "voltage"])
    t, v = raw["perf_counter_ts"].to_numpy(), raw["voltage"].to_numpy()
    keep = t >= t[0] + real_data.SKIP_START_SEC
    tg, x = real_data.preprocess(t[keep], v[keep])
    noise = real_data.robust_noise_uv(x[int(3 * FS):] if len(x) > 6 * FS else x)
    noisy = noise > real_data.QUALITY_MAX_UV
    if noisy:
        print(f"WARNING: session ka shor {noise:.0f} uV hai (limit {real_data.QUALITY_MAX_UV:.0f}). "
              "Graph bharose layak nahi.")

    ev_all = {}
    for f in paths.event_files(sid):
        d = pd.read_csv(f)
        ev_all[d["trial_id"].iloc[0]] = d

    xs = np.arange(int(EPOCH_SEC * FS)) / FS
    i0, i1 = int(WIN[0] * FS), int(WIN[1] * FS)
    rounds = []
    for _, r in pred.iterrows():
        d = ev_all.get(r["trial_id"])
        if d is None:
            continue
        row0, col0 = int(r["row"]) - 1, int(r["col"]) - 1
        full, ptp = real_data.cut_epochs(tg, x, d["onset_perf_counter"].to_numpy(),
                                         epoch_sec=EPOCH_SEC, feature=False)
        ok = real_data.artifact_mask(ptp)
        picked = (((d["event_type"] == "row") & (d["index"] == row0)) |
                  ((d["event_type"] == "col") & (d["index"] == col0))).to_numpy()
        a, b = full[ok & picked], full[ok & ~picked]
        if len(a) < 3 or len(b) < 3:
            continue
        diff = a.mean(0) - b.mean(0)
        ip = i0 + int(np.argmax(diff[i0:i1]))
        rounds.append({"n": int(r["round"]), "letter": str(r["predicted_letter"]),
                       "a": a, "b": b, "diff": diff, "ip": ip})
    if not rounds:
        print("Koi round use karne layak data nahi mila (EEG kam / kharab).")
        return

    word = "".join(" " if r["letter"] == "_" else r["letter"] for r in rounds)
    print(f"\nSession {sid}: {len(rounds)} round(s), predicted word: '{word}'")
    for r in rounds:
        print(f"  Round {r['n']}: letter '{r['letter']}' -> peak {xs[r['ip']] * 1000:.0f} ms, "
              f"+{r['diff'][r['ip']]:.1f} uV (picked - baaki)")

    n = len(rounds)
    ncols = min(n, 4)
    nrows_small = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(13, 5.5 + 2.6 * nrows_small))
    gs = fig.add_gridspec(1 + nrows_small, ncols, height_ratios=[2.4] + [1] * nrows_small)
    ax = fig.add_subplot(gs[0, :])
    n_r = len(rounds)
    for k, r in enumerate(rounds):
        c = COLORS[k % len(COLORS)]
        px, py = xs[r["ip"]], r["diff"][r["ip"]]
        ax.plot(xs, r["diff"], color=c, lw=1.8, alpha=0.9,
                label=f"Round {r['n']}: '{r['letter']}'  ({px * 1000:.0f} ms, {py:+.1f} uV)")
        ax.plot([px], [py], "o", color=c, ms=11, zorder=5)
        # letter ka dabba graph ke upar ek line me (overlap nahi), line peak point tak jaati hai
        lx = 0.06 + 0.88 * (k / max(n_r - 1, 1)) if n_r > 1 else 0.5
        ax.annotate(r["letter"], xy=(px, py), xycoords="data", xytext=(lx, 1.10),
                    textcoords="axes fraction", ha="center", va="center",
                    fontsize=17, fontweight="bold", color=c,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=2),
                    arrowprops=dict(arrowstyle="-", color=c, lw=1.2, alpha=0.8),
                    annotation_clip=False)
    ax.axvspan(*WIN, color="gold", alpha=0.15)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(0, EPOCH_SEC)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Picked letter ki flashes - baaki (uV)")
    title = f"Free mode: picked letters '{word}'  -  har round ka P300 peak point"
    if noisy:
        title = f"NOISY SESSION (shor {noise:.0f} uV) - bharose layak nahi\n" + title
        ax.set_title(title, color="red", fontweight="bold", pad=48)
    else:
        ax.set_title(title, fontweight="bold", pad=48)
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    for k, r in enumerate(rounds):
        sa = fig.add_subplot(gs[1 + k // ncols, k % ncols])
        c = COLORS[k % len(COLORS)]
        for arr, col, ls, lab in ((r["a"], "green", "-", "picked"), (r["b"], "red", "--", "baaki")):
            m = arr.mean(0)
            e = arr.std(0, ddof=1) / np.sqrt(len(arr))
            sa.plot(xs, m, color=col, ls=ls, lw=1.8, label=f"{lab} (n={len(arr)})")
            sa.fill_between(xs, m - e, m + e, color=col, alpha=0.12)
        px = xs[r["ip"]]
        sa.axvline(px, color=c, ls=":", lw=2)
        sa.plot([px], [r["a"].mean(0)[r["ip"]]], "o", color=c, ms=9, zorder=5)
        sa.axvspan(*WIN, color="gold", alpha=0.12)
        sa.axhline(0, color="k", lw=0.6)
        sa.set_title(f"Round {r['n']}: '{r['letter']}'  peak {px * 1000:.0f} ms", fontsize=10,
                     fontweight="bold", color=c)
        sa.set_xlim(0, EPOCH_SEC)
        if k % ncols == 0:
            sa.set_ylabel("uV")
        if k == 0:
            sa.legend(fontsize=7, loc="upper right")
    fig.text(0.5, 0.005,
             "Note: letter model ne khud chuna, isliye picked flashes me kuch difference shor se bhi aata hai. "
             "Asli saboot: jama calibration graph (erp_all) + train ka cross-validation.",
             ha="center", fontsize=8, color="gray")
    plt.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.8)
    out = os.path.join(folder, f"free_plot_{sid}.png")
    plt.savefig(out, dpi=130)
    print(f"\nSaved graph: {out}")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()