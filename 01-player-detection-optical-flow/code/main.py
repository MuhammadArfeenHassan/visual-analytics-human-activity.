"""
main.py  -  Visual Analytics for Human Activity: motion assignment
===================================================================

For each of the 5 videos (1 group case: soccer, 4 individual cases: Olympic
snatch and kettlebell swing, front and 45-degree views):

  Part 1  dense optical flow (Farneback)                  -> optical_flow.py
  Part 2  motion by block matching (full-search SAD)      -> block_matching.py
  Part 3  comparison optical flow vs block matching       -> motion_compare.py
  Part 4  justification / problems / solutions            -> report

and, for the soccer video, player detection + team assignment from colour +
space + time only (DBSCAN + K-means)                      -> soccer_players.py

Usage
-----
    python main.py                       # all videos, writes ./results
    python main.py --show                # also display live (screen-record this)
    python main.py --videos soccer       # a subset
    python main.py --data /path/to/videos --frames 50

Outputs (./results/<video>/)
    <video>_motion.mp4       2x2 mosaic: frame | Farneback  /  BM | overlay
    soccer_players.mp4       (soccer only) frames with team-coloured dots
    metrics.csv              per-frame-pair comparison numbers
    timeseries.png           motion magnitude + prediction PSNR over time
    snapshot.png             one representative mosaic frame
results/summary.csv          one row per video (means over all pairs)
"""
import argparse
import csv
import json
import os
import sys
import time

# Make the sibling modules (video_io.py, optical_flow.py, ...) importable no
# matter which folder the script is launched from (e.g. VS Code Code Runner).
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np

from video_io import load_frames, to_gray_smoothed
from optical_flow import farneback_flow, dis_flow, flow_to_color, draw_flow_arrows
from block_matching import (block_matching, block_vectors_to_dense,
                            draw_block_vectors)
from motion_compare import compare_pair
import soccer_players as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Per-video configuration
#   case       : "group" or "individual" (selects Farneback parameters)
#   max_width  : processing width (4K clips are downscaled to 960 px)
#   block      : block size for block matching
#   search     : BM search range (+- px); must exceed the largest motion
#                (measured: kettlebell up to ~36 px/frame at 960 px width)
# --------------------------------------------------------------------------
VIDEOS = {
    "soccer":        dict(file="114.mp4",       case="group",      max_width=None, block=16, search=24),
    "snatch_front":  dict(file="snatchF.mp4",   case="individual", max_width=960,  block=16, search=32),
    "snatch_45":     dict(file="snatchFL.mp4",  case="individual", max_width=960,  block=16, search=32),
    "kbswing_front": dict(file="KBswingF.mp4",  case="individual", max_width=960,  block=16, search=32),
    "kbswing_45":    dict(file="KBswingFL.mp4", case="individual", max_width=960,  block=16, search=32),
}


def label(img, text, pos=(10, 28), scale=0.7):
    """White text with a dark outline (readable on any background)."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def mosaic(tl, tr, bl, br, tile_w=640):
    """2 x 2 mosaic of equally sized tiles."""
    h, w = tl.shape[:2]
    tile_h = int(round(h * tile_w / w))
    rs = lambda im: cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    return np.vstack([np.hstack([rs(tl), rs(tr)]), np.hstack([rs(bl), rs(br)])])


def process_video(name, cfg, args):
    print(f"\n=== {name} ({cfg['file']}) ===")
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)

    frames, fps = load_frames(os.path.join(args.data, cfg["file"]),
                              n_frames=args.frames, max_width=cfg["max_width"])
    grays = [to_gray_smoothed(f) for f in frames]
    H, W = grays[0].shape
    print(f"  {len(frames)} frames, {W}x{H}, {fps:.0f} fps")

    # ---- soccer: player detection (colour + space + time, no motion) -----
    dets_pf, colors = None, None
    if cfg["case"] == "group":
        t0 = time.perf_counter()
        dets_pf, model, colors, _ = sp.detect_players(frames)
        print(f"  player detection: {time.perf_counter() - t0:.1f} s")
        vw = cv2.VideoWriter(os.path.join(out_dir, "soccer_players.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.play_fps, (W, H))
        for t, f in enumerate(frames):
            im = sp.draw_detections(f, dets_pf[t], colors)
            label(im, f"frame {t + 1}/{len(frames)}", (10, H - 15))
            vw.write(im)
            if args.show:
                cv2.imshow("Soccer - team detection (colour + space + time)", im)
                if cv2.waitKey(int(1000 / args.play_fps)) & 0xFF == 27:
                    args.show = False
        vw.release()
        with open(os.path.join(out_dir, "detections.json"), "w") as fh:
            json.dump([[dict(frame=d.frame, x=round(d.cx, 1), y=round(d.cy, 1),
                             team=["A", "B", "other"][d.team]) for d in ds]
                       for ds in dets_pf], fh)

    # ---- motion: optical flow + block matching + comparison ---------------
    rows, mosaics = [], []
    vw = None
    for t in range(len(frames) - 1):
        u8 = lambda g: np.clip(g, 0, 255).astype(np.uint8)
        flow, t_of = farneback_flow(u8(grays[t]), u8(grays[t + 1]), cfg["case"])
        flow_dis, _ = dis_flow(u8(grays[t]), u8(grays[t + 1]))   # cross-check only
        vec, info = block_matching(grays[t], grays[t + 1], cfg["block"], cfg["search"])
        m = compare_pair(grays[t], grays[t + 1], flow, vec, cfg["block"], cfg["search"],
                         flow2=flow_dis)
        m.update(pair=t, t_of=t_of, t_bm=info["seconds"])
        rows.append(m)

        # --- visualisation (same colour scale for both fields) ---
        vmax = max(np.percentile(np.linalg.norm(flow, axis=-1), 99), 2.0)
        bm_dense = block_vectors_to_dense(vec, cfg["block"], (H, W))
        base = frames[t].copy()
        if dets_pf is not None:
            base = sp.draw_detections(base, dets_pf[t], colors)
        tl = label(base.copy(), f"{name}  frame {t + 1}->{t + 2}")
        tr = label(flow_to_color(flow, vmax), f"Optical flow (Farneback) {1000 * t_of:.0f} ms")
        bl = label(flow_to_color(bm_dense, vmax),
                   f"Block matching B={cfg['block']} p={cfg['search']} {1000 * info['seconds']:.0f} ms")
        step = 32 if W > 1000 else 24
        ov = draw_flow_arrows(frames[t], flow, step=step, color=(0, 255, 0))
        ov = draw_block_vectors(ov, vec, cfg["block"], color=(0, 0, 255),
                                stride=2 if W > 1000 else 1)
        br = label(ov, f"OF green / BM red  EPE={m['epe_moving']:.2f}px "
                       f"PSNR OF {m['psnr_of']:.1f} BM {m['psnr_bm']:.1f}", scale=0.55)
        mos = mosaic(tl, tr, bl, br)
        if vw is None:
            vw = cv2.VideoWriter(os.path.join(out_dir, f"{name}_motion.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), args.play_fps,
                                 (mos.shape[1], mos.shape[0]))
        vw.write(mos)
        mosaics.append(mos)
        if args.show:
            cv2.imshow(f"{name} - optical flow vs block matching", mos)
            if cv2.waitKey(1) & 0xFF == 27:
                args.show = False
        if t % 10 == 0:
            print(f"  pair {t:2d}: EPE(moving)={m['epe_moving']:.2f}px "
                  f"AE={m['ae_moving']:.1f}deg PSNR zero/OF/BM="
                  f"{m['psnr_zero']:.1f}/{m['psnr_of']:.1f}/{m['psnr_bm']:.1f} dB")
    vw.release()
    if args.show:
        cv2.destroyAllWindows()

    # ---- save numbers + figures -------------------------------------------
    keys = ["pair", "epe_all", "epe_moving", "ae_all", "ae_moving", "frac_moving",
            "mag_of", "mag_bm", "psnr_zero", "psnr_of", "psnr_bm", "t_of", "t_bm",
            "psnr_dis", "epe_dis_bm", "epe_dis_of"]
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(keys)
        for r in rows:
            wr.writerow([r[k] if k == "pair" else f"{r[k]:.4f}" for k in keys])

    # representative snapshot = pair with the largest motion
    i_max = int(np.argmax([r["mag_of"] for r in rows]))
    cv2.imwrite(os.path.join(out_dir, "snapshot.png"), mosaics[i_max])

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    x = np.arange(len(rows)) + 1
    ax[0].plot(x, [r["mag_of"] for r in rows], label="Optical flow (Farneback)")
    ax[0].plot(x, [r["mag_bm"] for r in rows], label="Block matching")
    ax[0].set_xlabel("frame pair"); ax[0].set_ylabel("mean |v| per block (px)")
    ax[0].set_title(f"{name}: motion magnitude"); ax[0].legend(fontsize=8)
    ax[1].plot(x, [r["psnr_zero"] for r in rows], "k:", label="no motion")
    ax[1].plot(x, [r["psnr_of"] for r in rows], label="OF-compensated")
    ax[1].plot(x, [r["psnr_bm"] for r in rows], label="BM-compensated")
    ax[1].set_xlabel("frame pair"); ax[1].set_ylabel("PSNR (dB)")
    ax[1].set_title("motion-compensated prediction of frame t"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "timeseries.png"), dpi=130)
    plt.close(fig)

    summ = {k: float(np.mean([r[k] for r in rows])) for k in keys if k != "pair"}
    summ["video"] = name
    summ["snapshot_pair"] = i_max
    if dets_pf is not None:
        n = np.bincount([d.team for ds in dets_pf for d in ds], minlength=3)
        summ.update(det_per_frame=float(np.mean([len(d) for d in dets_pf])),
                    det_A=int(n[0]), det_B=int(n[1]), det_other=int(n[2]),
                    kmeans_k=int(model["km"].n_clusters), silhouette=float(model["sil"]))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=".", help="folder with the 5 videos")
    ap.add_argument("--out", default="results")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--videos", nargs="*", default=list(VIDEOS))
    ap.add_argument("--show", action="store_true", help="display while running")
    ap.add_argument("--play_fps", type=float, default=5.0,
                    help="playback rate of the output videos / live display")
    args = ap.parse_args()

    # Friendly check: are the videos where --data says they are?
    missing = [VIDEOS[v]["file"] for v in args.videos
               if not os.path.exists(os.path.join(args.data, VIDEOS[v]["file"]))]
    if missing:
        sys.exit(f"Could not find {missing} in '{os.path.abspath(args.data)}'.\n"
                 f"Put the videos there or pass --data <folder with the videos>.")

    os.makedirs(args.out, exist_ok=True)
    for v in args.videos:
        summ = process_video(v, VIDEOS[v], args)
        with open(os.path.join(args.out, v, "summary.json"), "w") as fh:
            json.dump(summ, fh, indent=1)

    # summary.csv collects every video processed so far in this output folder
    # (so videos can also be run one at a time)
    summaries = []
    for v in VIDEOS:
        f = os.path.join(args.out, v, "summary.json")
        if os.path.exists(f):
            with open(f) as fh:
                summaries.append(json.load(fh))
    keys = sorted({k for s in summaries for k in s} - {"video"})
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["video"] + keys)
        for s in summaries:
            wr.writerow([s["video"]] + [s.get(k, "") for k in keys])
    print(f"\nDone. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
