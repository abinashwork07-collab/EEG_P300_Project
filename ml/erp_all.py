r"""
ml/erp_all.py
=============
SAARE achhe calibration sessions ka jama (cumulative) P300 vs NON-P300 graph.
Jitne zyada sessions, utna saaf graph (agar P300 asli hai to).

Chalao:   python ml\erp_all.py
          python ml\erp_all.py --no-gate     (shor wale sessions bhi)
          python ml\erp_all.py --legacy      (purane data\ sessions bhi)
          python ml\erp_all.py --no-show     (sirf image save, window nahi)

Print karta hai:
  - har session ka P300 difference (kya har session me same dikha? -> repeatability)
  - jama data ka difference, noise, aur p-value (label shuffle test)
Graph: data\erp_all.png
"""

import os
import sys
import numpy as np

import matplotlib
if "--no-show" not in sys.argv:
    matplotlib.use("TkAgg")
else:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paths
import real_data

WIN = (0.25, 0.55)      # P300 window (s)
N_PERM = 2000


def window_mean(full, fs=real_data.FS):
    i0, i1 = int(WIN[0] * fs), int(WIN[1] * fs)
    return full[:, i0:i1].mean(axis=1)


def sem(a):
    return a.std(axis=0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros(a.shape[1])


def main():
    args = sys.argv[1:]
    gate = "--no-gate" not in args
    only = [a for a in args if not a.startswith("--")] or None
    print("Sessions padh raha hoon...")
    meta, _, used, infos = real_data.load_all(only, gate=gate, legacy="--legacy" in args,
                                              want_full_epochs=True)
    if meta is None:
        print("Koi achha calibration session nahi mila. Pehle python main.py se calibration chalao.")
        return

    fulls, labels, sess = [], [], []
    for sid in used:
        m = meta[meta["session"] == sid]
        f = infos[sid]["full"]
        good = np.isfinite(f).all(axis=1)
        fulls.append(f[good]); labels.append(m["is_target"].to_numpy()[good])
        sess.append(np.full(good.sum(), sid))
    full = np.vstack(fulls); y = np.concatenate(labels).astype(int); sess = np.concatenate(sess)
    t = np.arange(full.shape[1]) / real_data.FS

    tgt, non = full[y == 1], full[y == 0]
    diff = tgt.mean(0) - non.mean(0)
    # P300 peak point: 250-550 ms ke andar target - non-target ka sabse bada difference
    i0, i1 = int(WIN[0] * real_data.FS), int(WIN[1] * real_data.FS)
    ip = i0 + int(np.argmax(diff[i0:i1]))
    t_pk, pk_diff = t[ip], diff[ip]
    wm = window_mean(full)
    obs = wm[y == 1].mean() - wm[y == 0].mean()

    # label-shuffle test (trial ke andar nahi, simple): kya itna difference sirf shor se aa sakta hai?
    rng = np.random.default_rng(0)
    cnt = 0
    for _ in range(N_PERM):
        yy = rng.permutation(y)
        cnt += (wm[yy == 1].mean() - wm[yy == 0].mean()) >= obs
    p = (cnt + 1) / (N_PERM + 1)

    print(f"\nIstemal hue {len(used)} session(s), {len(y)} epochs ({int(y.sum())} target, {int((1 - y).sum())} non-target)")
    print(f"\nHar session me P300 difference (target - non-target, {int(WIN[0]*1000)}-{int(WIN[1]*1000)} ms ka average):")
    per_sess = {}
    for sid in used:
        s = sess == sid
        d = wm[s & (y == 1)].mean() - wm[s & (y == 0)].mean()
        per_sess[sid] = d
        print(f"  {sid}: {d:+6.1f} uV")
    pos = sum(v > 0 for v in per_sess.values())
    print(f"\nJama data: difference {obs:+.1f} uV   |  p-value (shor se aane ka chance) = {p:.3f}")
    print(f"P300 peak point: {t_pk * 1000:.0f} ms par, target non-target se {pk_diff:+.1f} uV upar")
    if len(used) >= 2:
        print(f"{pos} / {len(used)} sessions me difference positive (asli P300 har session me positive hota hai)")
    if p < 0.01 and pos == len(used):
        print("NATIJA: P300 jaisa asar saaf hai aur har session me repeat ho raha hai.")
    elif p < 0.05:
        print("NATIJA: Kuch asar hai par pakka nahi. Aur sessions jodo, phir dekho.")
    else:
        print("NATIJA: Abhi shor se alag nahi dikh raha. Aur sessions jodo / contact sudharo.")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for arr, c, ls, lab in ((tgt, "green", "-", f"P300 (n={len(tgt)})"),
                            (non, "red", "--", f"NON-P300 (n={len(non)})")):
        m, e = arr.mean(0), sem(arr)
        a1.plot(t, m, color=c, ls=ls, lw=2.5, label=lab)
        a1.fill_between(t, m - e, m + e, color=c, alpha=0.15)
    a1.axvspan(*WIN, color="gold", alpha=0.15)
    a1.axhline(0, color="k", lw=0.8)
    a1.axvline(t_pk, color="royalblue", ls=":", lw=2)
    a1.plot([t_pk], [tgt.mean(0)[ip]], "o", color="darkgreen", ms=10, zorder=5)
    top = tgt.mean(0)
    a1.annotate(f"P300 peak\n{t_pk * 1000:.0f} ms\n{pk_diff:+.1f} uV vs non-target",
                xy=(t_pk, top[ip]), xytext=(min(t_pk + 0.12, 0.8), top[ip] + 0.2 * (top.max() - top.min() + 1e-9)),
                arrowprops=dict(arrowstyle="->", color="royalblue"),
                fontsize=11, fontweight="bold", color="royalblue",
                bbox=dict(boxstyle="round", fc="white", ec="royalblue", alpha=0.9))
    a1.set_ylabel("Amplitude (uV at electrodes)")
    a1.set_title(f"P300 vs NON-P300 - {len(used)} session(s) jama   |   diff {obs:+.1f} uV, p={p:.3f}")
    a1.legend(loc="upper right")
    for sid in used:
        s = sess == sid
        d = full[s & (y == 1)].mean(0) - full[s & (y == 0)].mean(0)
        a2.plot(t, d, lw=0.8, alpha=0.5, label=sid)
    a2.plot(t, diff, color="black", lw=2.5, label="jama")
    a2.plot([t_pk], [pk_diff], "o", color="royalblue", ms=10, zorder=5)
    a2.axvline(t_pk, color="royalblue", ls=":", lw=2)
    a2.axvspan(*WIN, color="gold", alpha=0.15)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xlabel("Time (s)")
    a2.set_ylabel("Target - Non-target (uV)")
    a2.set_title("Difference har session ka (patli) aur jama (mota) - kya sab ek jaisi dikh rahi hain?")
    a2.legend(fontsize=7, ncol=2, loc="upper right")
    plt.tight_layout()
    out = os.path.join(paths.DATA_DIR, "erp_all.png")
    plt.savefig(out, dpi=120)
    print(f"\nSaved graph: {out}")
    if "--no-show" not in args:
        plt.show()


if __name__ == "__main__":
    main()