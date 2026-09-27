"""
main.py  -  Optical flow and block-matching motion on 50-frame sequences
=======================================================================

Sequences (50 consecutive frames each):
    Case 1 (group)      : soccer broadcast clip from the Kaggle
                          "football-soccer-videos-dataset"  (114.mp4)
    Case 2 (individual) : KBswingF.mp4, KBswingFL.mp4, snatchF.mp4, snatchFL.mp4

For every pair of consecutive frames (t-1, t):
    (i)  dense optical flow           (optical_flow.py, Farneback)
    (ii) block-matching displacements (block_matching.py, hierarchical
         coarse-to-fine search + SAD-aware vector-median cleaning)
Outputs per sequence:
    (a) a randomly chosen pair (t-1, t): the optical-flow field and the
        displacement field, each drawn separately as arrows on frame t-1
    (b) a video with, at every instant, the spatial heatmap of |optical flow|
        next to the heatmap of |displacement|

Usage
-----
    python main.py --data <folder with the 5 videos>            # everything
    python main.py --data <folder> --show                       # + live display
    python main.py --data <folder> --videos snatch_front        # a subset
"""
import argparse
import csv
import json
import os
import sys
import time

# make the sibling modules importable from any working directory
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from video_io import load_frames, to_gray_smoothed
from optical_flow import farneback_flow, flow_on_grid
from block_matching import (block_matching_hierarchical, block_matching_exhaustive,
                            clean_vectors, upsample_vectors, candidates_per_block)
from visualize import arrow_scale, quiver_on_frame, heatmap_frame


# --------------------------------------------------------------------------
# Per-sequence settings
#   case      : selects the Farneback parameters (optical_flow.py)
#   max_width : 4K clips are processed at 960x540 (see video_io.py)
#   block     : block size (px) for block matching
#   search    : max displacement searched (px); set above the largest motion
#               measured in each clip (kettlebell ~36 px/frame at 960 px)
#   start     : first frame of the 50-frame window
# --------------------------------------------------------------------------
VIDEOS = {
    "soccer":        dict(file="114.mp4",       case="group",      max_width=None, block=16, search=24, start=0),
    "snatch_front":  dict(file="snatchF.mp4",   case="individual", max_width=960,  block=16, search=32, start=0),
    "snatch_45":     dict(file="snatchFL.mp4",  case="individual", max_width=960,  block=16, search=32, start=0),
    "kbswing_front": dict(file="KBswingF.mp4",  case="individual", max_width=960,  block=16, search=32, start=0),
    "kbswing_45":    dict(file="KBswingFL.mp4", case="individual", max_width=960,  block=16, search=32, start=0),
}


def show(win, img, wait_ms):
    """Display for the screen recording; returns False if Esc was pressed."""
    cv2.imshow(win, img)
    return (cv2.waitKey(wait_ms) & 0xFF) != 27


def process(name, cfg, args, rng):
    print(f"\n=== {name}  ({cfg['file']}) ===")
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)

    frames, fps = load_frames(os.path.join(args.data, cfg["file"]), args.frames,
                              start=cfg["start"], max_width=cfg["max_width"])
    n = len(frames)
    gray_f = [to_gray_smoothed(f) for f in frames]                 # float32
    gray_u8 = [np.clip(g, 0, 255).astype(np.uint8) for g in gray_f]
    H, W = gray_f[0].shape
    B = cfg["block"]
    print(f"  {n} frames at {W}x{H}; block {B}x{B}, search +-{cfg['search']} px")

    # the random pair (t-1, t) for part (a); t in 1..n-1
    t_pick = int(rng.integers(1, n))
    print(f"  random pair for (a): frames {t_pick - 1} -> {t_pick}")

    # ---------------- pass 1: motion for every consecutive pair ------------
    rows, mags_of, mags_bm = [], [], []
    picked = None
    for t in range(1, n):
        flow, t_of = farneback_flow(gray_u8[t - 1], gray_u8[t], cfg["case"])
        vec_raw, info = block_matching_hierarchical(gray_f[t - 1], gray_f[t], B, cfg["search"])
        t0 = time.perf_counter()
        vec, changed = clean_vectors(vec_raw, gray_f[t - 1], gray_f[t], B)
        t_clean = time.perf_counter() - t0

        m_of = np.hypot(flow[..., 0], flow[..., 1])
        m_bm = np.linalg.norm(upsample_vectors(vec, B, (H, W)), axis=-1)
        mags_of.append(m_of.astype(np.float16))
        mags_bm.append(m_bm.astype(np.float16))

        # block-level agreement with optical flow (flow averaged per block)
        nby, nbx = vec.shape[:2]
        of_b = cv2.resize(flow[:nby * B, :nbx * B], (nbx, nby), interpolation=cv2.INTER_AREA)
        mov = (np.linalg.norm(of_b, axis=-1) > 1) | (np.linalg.norm(vec, axis=-1) > 1)
        epe = np.linalg.norm(vec - of_b, axis=-1)
        rows.append(dict(pair=t, t_of=t_of, t_bm=info["seconds"], t_clean=t_clean,
                         mean_of=float(m_of.mean()), mean_bm=float(m_bm.mean()),
                         p99_of=float(np.percentile(m_of, 99)),
                         p99_bm=float(np.percentile(m_bm, 99)),
                         frac_moving=float(mov.mean()),
                         epe_moving=float(epe[mov].mean()) if mov.any() else 0.0,
                         frac_cleaned=changed))
        if t == t_pick:
            picked = dict(flow=flow, vec=vec, vec_raw=vec_raw)
        if t % 10 == 0:
            print(f"  pair {t:2d}: OF {1000 * t_of:4.0f} ms, BM {1000 * info['seconds']:4.0f} ms, "
                  f"mean |v| OF {m_of.mean():.2f} / BM {m_bm.mean():.2f} px, "
                  f"{100 * changed:.0f}% vectors cleaned")

    # one colour scale for the whole sequence and both methods
    # (magnitudes are stored as float16 to save memory; they are converted to
    # float32 before np.percentile - on some NumPy versions the percentile
    # index arithmetic is done in the array's dtype and overflows in float16.
    # Every 2nd pixel is enough for a 99.5th percentile and uses 4x less RAM.)
    def p995(mags):
        return float(np.percentile(np.stack([m[::2, ::2] for m in mags]).astype(np.float32), 99.5))
    vmax = max(p995(mags_of), p995(mags_bm), 1.0)
    if not np.isfinite(vmax):
        vmax = 1.0

    # ---------------- (a) vector fields for the random pair ----------------
    f_prev = frames[t_pick - 1]
    X, Y, U, V = flow_on_grid(picked["flow"], B)
    nby, nbx = picked["vec"].shape[:2]
    Xb, Yb = np.meshgrid(np.arange(nbx) * B + B / 2, np.arange(nby) * B + B / 2)
    Ub, Vb = picked["vec"][..., 0], picked["vec"][..., 1]
    k = arrow_scale(np.concatenate([np.hypot(U, V).ravel(), np.hypot(Ub, Vb).ravel()]), B)
    vmax_a = float(max(np.percentile(np.hypot(U, V), 99.5), np.percentile(np.hypot(Ub, Vb), 99.5), 1.0))
    tag = f"{t_pick - 1:02d}-{t_pick:02d}"
    p_of = os.path.join(out, f"a_optical_flow_frames_{tag}.png")
    p_bm = os.path.join(out, f"a_block_matching_frames_{tag}.png")
    quiver_on_frame(f_prev, X, Y, U, V, k,
                    f"{name}: optical flow, frames {t_pick - 1}->{t_pick}, on frame {t_pick - 1}",
                    p_of, vmax=vmax_a)
    quiver_on_frame(f_prev, Xb, Yb, Ub, Vb, k,
                    f"{name}: block matching, frames {t_pick - 1}->{t_pick}, on frame {t_pick - 1}",
                    p_bm, vmax=vmax_a)
    # extra (for the report): raw vs cleaned block vectors = the noise issue
    quiver_on_frame(f_prev, Xb, Yb, picked["vec_raw"][..., 0], picked["vec_raw"][..., 1], k,
                    f"{name}: block matching BEFORE cleaning, frames {t_pick - 1}->{t_pick}",
                    os.path.join(out, f"extra_block_matching_raw_{tag}.png"), vmax=vmax_a)

    if args.show:
        for pth in (p_of, p_bm):
            im = cv2.imread(pth)
            if not show("(a) motion field on frame t-1", im, args.still_ms):
                args.show = False
                break

    # ---------------- (b) heatmap video ------------------------------------
    vpath = os.path.join(out, f"b_heatmap_video_{name}.mp4")
    vw = None
    for t in range(1, n):
        r = rows[t - 1]
        img = heatmap_frame(frames[t - 1], mags_of[t - 1], mags_bm[t - 1], vmax, name, t,
                            n - 1, r["t_of"], r["t_bm"])
        if vw is None:
            vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                 (img.shape[1], img.shape[0]))
        vw.write(img)
        if t == t_pick:
            cv2.imwrite(os.path.join(out, f"b_heatmap_frame_{tag}.png"), img)
        if args.show and not show("(b) magnitude heatmaps", img, int(1000 / args.fps)):
            args.show = False
    vw.release()
    if args.show:
        cv2.destroyAllWindows()

    # ---------------- numbers and plots ------------------------------------
    keys = list(rows[0].keys())
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k2: (r[k2] if k2 == "pair" else round(r[k2], 4)) for k2 in keys})

    x = [r["pair"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].plot(x, [r["mean_of"] for r in rows], label="optical flow")
    ax[0].plot(x, [r["mean_bm"] for r in rows], label="block matching")
    ax[0].axvline(t_pick, color="gray", ls=":", lw=1)
    ax[0].set_xlabel("pair (t-1, t)"); ax[0].set_ylabel("mean |v| (px/frame)")
    ax[0].set_title(f"{name}: mean motion magnitude"); ax[0].legend(fontsize=8)
    ax[1].plot(x, [1000 * r["t_of"] for r in rows], label="optical flow")
    ax[1].plot(x, [1000 * (r["t_bm"] + r["t_clean"]) for r in rows], label="block matching (+cleaning)")
    ax[1].set_xlabel("pair (t-1, t)"); ax[1].set_ylabel("ms per pair")
    ax[1].set_title("runtime"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "timeseries.png"), dpi=120); plt.close(fig)

    # ---------------- complexity benchmark on the random pair -------------
    vh, info = block_matching_hierarchical(gray_f[t_pick - 1], gray_f[t_pick], B, cfg["search"])
    ve, t_ex = block_matching_exhaustive(gray_f[t_pick - 1], gray_f[t_pick], B, cfg["search"])
    same = float(np.mean(np.linalg.norm(vh - ve, axis=-1) < 0.5))
    ops = candidates_per_block(B, cfg["search"])
    print(f"  exhaustive {t_ex:.2f} s vs hierarchical {info['seconds']:.2f} s "
          f"({t_ex / info['seconds']:.1f}x); {100 * same:.0f}% identical vectors")

    summ = dict(video=name, frames=n, width=W, height=H, pair_a=t_pick, vmax=vmax, arrow_x=k,
                t_of_ms=1000 * np.mean([r["t_of"] for r in rows]),
                t_bm_ms=1000 * np.mean([r["t_bm"] for r in rows]),
                t_clean_ms=1000 * np.mean([r["t_clean"] for r in rows]),
                mean_of=np.mean([r["mean_of"] for r in rows]),
                mean_bm=np.mean([r["mean_bm"] for r in rows]),
                max_p99_of=max(r["p99_of"] for r in rows),
                epe_moving=np.mean([r["epe_moving"] for r in rows]),
                frac_cleaned=np.mean([r["frac_cleaned"] for r in rows]),
                exh_ms=1000 * t_ex, hier_ms_bench=1000 * info["seconds"], identical=same,
                ops_exhaustive=ops["exhaustive"], ops_hierarchical=ops["hierarchical"])
    summ = {k2: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
            for k2, v in summ.items()}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=".", help="folder containing the 5 videos")
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--frames", type=int, default=50, help="consecutive frames per sequence")
    ap.add_argument("--videos", nargs="*", default=list(VIDEOS), choices=list(VIDEOS))
    ap.add_argument("--seed", type=int, default=2026, help="seed for the random pair in (a)")
    ap.add_argument("--fps", type=float, default=5.0, help="playback rate of the heatmap videos")
    ap.add_argument("--show", action="store_true", help="display results while running")
    ap.add_argument("--still_ms", type=int, default=3000, help="(a) images display time")
    args = ap.parse_args()

    missing = [VIDEOS[v]["file"] for v in args.videos
               if not os.path.exists(os.path.join(args.data, VIDEOS[v]["file"]))]
    if missing:
        sys.exit(f"Could not find {missing} in '{os.path.abspath(args.data)}'.\n"
                 f"Pass --data <folder containing the videos>.")

    os.makedirs(args.out, exist_ok=True)
    for v in args.videos:
        # one generator per sequence, seeded by (seed, sequence index): the
        # random pair is reproducible and does not depend on which subset
        # of videos is run
        process(v, VIDEOS[v], args, np.random.default_rng([args.seed, list(VIDEOS).index(v)]))

    # collect the per-sequence summaries into one table
    rows = []
    for v in VIDEOS:
        f = os.path.join(args.out, v, "summary.json")
        if os.path.exists(f):
            with open(f) as fh:
                rows.append(json.load(fh))
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nDone. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
