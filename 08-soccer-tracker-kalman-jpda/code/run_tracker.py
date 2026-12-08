"""
run_tracker.py - run the multi-player tracker on a soccer video segment
=======================================================================
    python run_tracker.py --show
    python run_tracker.py --start 2236 --end 2395 --video ../data/104.mp4 --show

Shows (and writes to outputs/tracking.mp4) four views per frame:
  top-left     YOLO detections with confidence (grey = discarded: off the pitch / weak / size)
  top-right    Kalman predictions: predicted box (dashed) and 2-sigma position ellipse
  bottom-left  association: Hungarian decision (solid line prediction -> detection) and,
               where a track has several plausible detections, the JPDA probabilities beta
  bottom-right final tracks: posterior box, ID, and the trajectory of each track
               (past positions mapped into the current frame through the camera motion)
Writes outputs/track_log.json (every track's per-frame prior, posterior, detection,
association probabilities and cost terms) and outputs/tracks.csv (final positions).
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)

_missing = []
for _m, _p in [("cv2", "opencv-python"), ("numpy", "numpy"), ("matplotlib", "matplotlib")]:
    try:
        __import__(_m)
    except ImportError:
        _missing.append(_p)
if _missing:
    sys.exit("Missing packages: " + ", ".join(_missing) + "\nInstall with:  python -m pip install -r requirements.txt")

import cv2
import numpy as np

import viz as V
from detect import cached_detections, read_segment
from tracker import Tracker


def run(video, start, end, show=False, write_video=True, out_dir=None, verbose=True, **tracker_kw):
    out_dir = out_dir or os.path.join(ROOT, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    dets = cached_detections(video, start, end)
    T = Tracker(**tracker_kw)
    frames_info, vw, t0 = [], None, time.time()
    for i, f in read_segment(video, start, end):
        info = T.step(f, i, dets.get(i, []))
        frames_info.append(info)
        if write_video or show:
            panel = draw_frame(f, i, info, T, start)
            if write_video:
                if vw is None:
                    vw = cv2.VideoWriter(os.path.join(out_dir, "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12,
                                         (panel.shape[1], panel.shape[0]))
                vw.write(panel)
            if show:
                s = min(1.0, 1600 / panel.shape[1], 950 / panel.shape[0])
                cv2.imshow("Tracker: detections | predictions | association | tracks", cv2.resize(panel, None, fx=s, fy=s))
                if (cv2.waitKey(1) & 0xFF) == 27:
                    show = False; cv2.destroyAllWindows()
        if verbose and (i - start) % 20 == 0:
            print(f"  frame {i}: {len(info['dets'])} detections, {len(info['confirmed'])} confirmed tracks, "
                  f"{len(info['new'])} new, joint events {info['n_events']}  ({time.time() - t0:.0f}s)")
    if vw is not None:
        vw.release()
    if show:
        cv2.destroyAllWindows()
    return T, frames_info


def draw_frame(f, i, info, T, start):
    fm = V.FrameMap(start, T.A_hist)
    a = f.copy()                                       # detections
    for d, why in info["dropped"]:
        cv2.rectangle(a, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (140, 140, 140), 1)
    for d in info["dets"]:
        col = (0, 255, 255) if d[4] >= T.conf_new else (0, 160, 255)
        cv2.rectangle(a, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), col, 2)
        cv2.putText(a, f"{d[4]:.2f}", (int(d[0]), int(d[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    V.title(a, f"frame {i}: YOLO detections ({len(info['dets'])} kept, {len(info['dropped'])} discarded)")

    b = f.copy()                                       # predictions
    c = f.copy()                                       # association
    e = f.copy()                                       # final tracks
    for t in T.all_tracks():
        h = [r for r in t.history if r["frame"] == i]
        if not h:
            continue
        r = h[0]
        col = V.colour(t.id)
        if r["prior"] is not None:
            V.dashed_rect(b, r["prior"], col, 2)
            V.ellipse(b, V.centre(r["prior"]), r["prior_cov"], col, 2.0, 1)
            V.label(b, str(t.id), (r["prior"][0], r["prior"][1]), col, 0.4)
            pc = V.centre(r["prior"])
            if r["det"] is not None:
                cv2.line(c, tuple(pc.astype(int)), tuple(V.centre(r["det"]).astype(int)), col, 2, cv2.LINE_AA)
            if len(r["beta"]) >= 2:                     # ambiguous: show the probabilities
                for jj, bv in r["beta"].items():
                    dj = info["dets"][int(jj)]
                    cv2.line(c, tuple(pc.astype(int)), tuple(V.centre(dj).astype(int)), col, 1, cv2.LINE_AA)
                    q = (pc + V.centre(dj)) / 2
                    cv2.putText(c, f"{bv:.2f}", (int(q[0]), int(q[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(c, tuple(pc.astype(int)), 3, col, -1)
        if t.state == "confirmed" or r["state"] == "confirmed":
            past = [(q["frame"], V.foot(q["post"])) for q in t.history if q["frame"] <= i and q["frame"] >= i - 60]
            pts = np.vstack([fm.to(p, k, i) for k, p in past]) if past else []
            V.trail(e, pts, col, 2)
            bx = r["post"]
            if r["matched"]:
                cv2.rectangle(e, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), col, 2)
            else:
                V.dashed_rect(e, bx, col, 2)
            V.label(e, str(t.id), (bx[0], bx[1]), col, 0.45)
    for d in info["dets"]:
        cv2.rectangle(c, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (230, 230, 230), 1)
    V.title(b, "Kalman prediction: box (dashed) + 2-sigma position ellipse")
    V.title(c, "association: Hungarian decision (thick), JPDA beta where ambiguous")
    V.title(e, f"final tracks: {len(info['confirmed'])} confirmed (dashed = coasting)")
    top = np.hstack([a, b]); bot = np.hstack([c, e])
    panel = np.vstack([top, bot])
    return cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def save_log(T, frames_info, start, end, out_dir):
    tracks = []
    for t in T.all_tracks():
        tracks.append(dict(id=t.id, born=t.born, state=t.state, end_reason=getattr(t, "end_reason", "alive at end"),
                           hits=t.hits, history=t.history))
    json.dump(dict(start=start, end=end, camera=[np.asarray(A).tolist() for A in T.A_hist],
                   frames=[{k: v for k, v in fi.items() if k != "dropped"} | {"dropped": [d for d, _ in fi["dropped"]],
                                                                                "dropped_why": [w for _, w in fi["dropped"]]}
                           for fi in frames_info], tracks=tracks),
              open(os.path.join(out_dir, "track_log.json"), "w"))
    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "track_id", "state", "matched", "x1", "y1", "x2", "y2", "det_conf"])
        for t in T.all_tracks():
            for r in t.history:
                w.writerow([r["frame"], t.id, r["state"], int(r["matched"])] + [round(v, 1) for v in r["post"]] +
                           ["" if r["det"] is None else r["det"][4]])


def summary(T, frames_info):
    confirmed = [t for t in T.all_tracks() if any(r["state"] == "confirmed" for r in t.history)]
    lengths = [sum(1 for r in t.history) for t in confirmed]
    n_det = sum(len(fi["dets"]) for fi in frames_info)
    n_match = sum(len(fi["matches"]) for fi in frames_info)
    rows = [r for t in confirmed for r in t.history if r["state"] == "confirmed"]
    ambiguous = sum(1 for r in rows if sum(v > 0.05 for v in r["beta"].values()) >= 2)
    coasting = sum(1 for r in rows if not r["matched"])
    reasons = {}
    for t in T.dead:
        reasons[t.end_reason] = reasons.get(t.end_reason, 0) + 1
    return dict(frames=len(frames_info), detections_kept=n_det, matched_detections=n_match,
                detections_discarded=sum(len(fi["dropped"]) for fi in frames_info),
                track_frames=len(rows), ambiguous_track_frames=ambiguous, coasting_track_frames=coasting,
                ended=reasons,
                mean_joint_events=float(np.mean([fi["n_events"] for fi in frames_info])),
                tracks_started=len(T.all_tracks()), tracks_confirmed=len(confirmed),
                mean_confirmed_length=float(np.mean(lengths)) if lengths else 0.0,
                confirmed_per_frame=float(np.mean([len(fi["confirmed"]) for fi in frames_info])),
                max_joint_events=int(max(fi["n_events"] for fi in frames_info)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=os.path.join(ROOT, "data", "104.mp4"))
    ap.add_argument("--start", type=int, default=2236)
    ap.add_argument("--end", type=int, default=2395)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-camera", action="store_true", help="switch off camera-motion compensation")
    args = ap.parse_args()
    out = os.path.join(ROOT, "outputs")
    print(f"== Tracking frames {args.start}-{args.end} of {os.path.basename(args.video)}")
    T, fi = run(args.video, args.start, args.end, show=args.show, out_dir=out, use_camera=not args.no_camera)
    save_log(T, fi, args.start, args.end, out)
    s = summary(T, fi)
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("Summary:", s)
    print("Done. Results in", os.path.abspath(out))


if __name__ == "__main__":
    main()
