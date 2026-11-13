"""
evaluate_all.py - robustness checks beyond the chosen triplets
==============================================================
    python evaluate_all.py

1. Frame gap: every triplet (t, t+s, t+2s) of every clip for gaps of 1/60, 1/30, 1/15 and
   2/15 s - how do ICP and IK degrade when the motion between frames grows?
2. Weights of the IK objective (lecture: "tune weights on validation examples - not only on
   one successful pose"): lambda_len (limb-length prior) and lambda_obs (YOLO data term) are
   chosen on one movement and checked on the other one.
Writes outputs/sweep_gap.csv, sweep_weights.csv and the figures gap_sweep.png, weights_sweep.png.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import predict_pose as PP

GAPS = [1 / 60, 1 / 30, 1 / 15, 2 / 15]


def PP_short(n):
    return n.replace("Spin_discus_error_6_", "Discus ").replace("Running_79_", "Running ")


def triplets(G, step, stride=1):
    return range(0, len(G) - 2 * step, stride)


def main():
    root = os.path.dirname(HERE)
    data, out = os.path.join(root, "data"), os.path.join(root, "outputs")
    os.makedirs(out, exist_ok=True)
    clips = []
    for movement, take, views in PP.CLIPS:
        for v in views:
            c = PP.load_clip(data, f"{take}_{v}")
            c["movement"] = movement
            clips.append(c)

    # ---- 1. frame gap ---------------------------------------------------------
    rows = []
    for c in clips:
        G = c["gt"]
        for gap in GAPS:
            step = max(1, int(round(gap * c["fps"])))
            errs = {m: [] for m in ["static", "const_velocity", "icp", "ik_trend"]}
            good = []
            for t in triplets(G, step):
                pr, inf = PP.predict_all(G[t], G[t + step], with_info=True)
                good.append(inf["icp"]["correct_matches"] / 12)
                for m in errs:
                    errs[m].append(PP.mpjpe_abs(pr[m], G[t + 2 * step]))
            rows.append(dict(movement=c["movement"], clip=c["name"], gap_ms=round(1000 * gap, 1), step=step,
                             n=len(errs["icp"]), icp_correct_matches_pct=100 * float(np.mean(good)),
                             **{m: float(np.median(v)) for m, v in errs.items()}))
            print(f"{c['name']:<28} gap {1000 * gap:5.1f} ms  " + "  ".join(f"{m}={np.median(v):.2f}" for m, v in errs.items()) + f"  ICP matches ok {100 * np.mean(good):.0f}%")
    with open(os.path.join(out, "sweep_gap.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    for k, mv in enumerate(dict.fromkeys(c["movement"] for c in clips)):
        for m, col, lab in [("static", "#bbbbbb", "static"), ("const_velocity", "#f0b030", "const. velocity"),
                            ("icp", "#d62728", "(a) ICP"), ("ik_trend", "#1f77b4", "(b) IK trend")]:
            rr = [r for r in rows if r["movement"] == mv]
            gaps = sorted(set(r["gap_ms"] for r in rr))
            ax[k].plot(gaps, [np.mean([r[m] for r in rr if r["gap_ms"] == g]) for g in gaps], "o-", c=col, label=lab)
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_xticks(gaps); ax[k].set_xticklabels([f"{g:.0f}" for g in gaps])
        ax[k].xaxis.set_minor_formatter(mticker.NullFormatter())
        ax[k].set_xlabel("time between t and t+1 (ms)"); ax[k].set_ylabel("median MPJPE (px)"); ax[k].grid(alpha=0.3, which="both")
        ax[k].set_title(mv + " (mean of the two views)", fontsize=10)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "gap_sweep.png"), dpi=130); plt.close(fig)

    # ---- 2. weights of the IK objective ------------------------------------------
    wrows = []
    step_gap = 1 / 30
    for c in clips:
        G, Y = c["gt"], c["yolo"]
        step = max(1, int(round(step_gap * c["fps"])))
        for lam_len in [0.0, 0.03, 0.1, 0.3, 1.0]:
            e = [PP.mpjpe_abs(PP.predict_all(G[t], G[t + step], lam_len=lam_len)["ik_trend"], G[t + 2 * step])
                 for t in triplets(G, step, 2)]
            wrows.append(dict(clip=c["name"], movement=c["movement"], term="lam_len", value=lam_len, median_mpjpe=float(np.median(e))))
        if Y is not None:
            for corr in (False, True):
                for lam_obs in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
                    e = []
                    for t in triplets(G, step, 2):
                        o = Y[t + 2 * step]
                        pr = PP.predict_all(G[t], G[t + step], o[:, :2], o[:, 2], lam_obs=lam_obs,
                                            obs_prev=Y[[t, t + step], :, :2] if corr else None)
                        if "ik_trend_yolo" in pr:
                            e.append(PP.mpjpe_abs(pr["ik_trend_yolo"], G[t + 2 * step]))
                    wrows.append(dict(clip=c["name"], movement=c["movement"],
                                      term="lam_obs_corrected" if corr else "lam_obs_raw", value=lam_obs,
                                      median_mpjpe=float(np.median(e))))
            e = [PP.mpjpe_abs(Y[t + 2 * step][:, :2], G[t + 2 * step]) for t in triplets(G, step, 2)]
            wrows.append(dict(clip=c["name"], movement=c["movement"], term="yolo_alone_raw", value=np.inf, median_mpjpe=float(np.median(e))))
            e = [PP.mpjpe_abs(Y[t + 2 * step][:, :2] - ((Y[t, :, :2] - G[t]) + (Y[t + step, :, :2] - G[t + step])) / 2,
                              G[t + 2 * step]) for t in triplets(G, step, 2)]
            wrows.append(dict(clip=c["name"], movement=c["movement"], term="yolo_alone_corrected", value=np.inf,
                              median_mpjpe=float(np.median(e))))
        print(c["name"], "weights done")
    with open(os.path.join(out, "sweep_weights.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(wrows[0].keys())); w.writeheader()
        for r in wrows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for c in clips:
        rr = [r for r in wrows if r["clip"] == c["name"] and r["term"] == "lam_len"]
        ax[0].plot([r["value"] + 1e-3 for r in rr], [r["median_mpjpe"] for r in rr], "o-", label=PP_short(c["name"]))
        for k, (term, alone) in enumerate([("lam_obs_raw", "yolo_alone_raw"), ("lam_obs_corrected", "yolo_alone_corrected")]):
            rr = [r for r in wrows if r["clip"] == c["name"] and r["term"] == term]
            if rr:
                l, = ax[1 + k].plot([r["value"] for r in rr], [r["median_mpjpe"] for r in rr], "o-")
                ya = [r for r in wrows if r["clip"] == c["name"] and r["term"] == alone]
                ax[1 + k].axhline(ya[0]["median_mpjpe"], ls=":", c=l.get_color())
    for a, t in zip(ax, ["limb-length weight (trend only)", "YOLO weight, raw YOLO (dotted: YOLO alone)",
                         "YOLO weight, offset-corrected YOLO"]):
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylabel("median MPJPE (px)"); a.grid(alpha=0.3, which="both")
        a.set_title(t, fontsize=9)
    ax[0].set_xlabel("lambda_len"); ax[1].set_xlabel("lambda_obs"); ax[2].set_xlabel("lambda_obs")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "weights_sweep.png"), dpi=130); plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
