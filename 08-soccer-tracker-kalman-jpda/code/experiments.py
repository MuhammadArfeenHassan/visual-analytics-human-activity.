"""
experiments.py - how much does each component matter? (ablations)
=================================================================
    python experiments.py

There are no identity labels for this video, so the tracks of the full tracker were checked
by eye (the identity gallery, every 12th frame of every track, outputs/id_gallery.jpg) and
used as the *reference*. Every variant is compared with it frame by frame (CLEAR-MOT style):
reference boxes and the variant's confirmed boxes are matched with the Hungarian algorithm
(IoU >= 0.5); then
  ID switches      a reference player whose matched variant ID changes
  fragments        number of different variant IDs a reference player gets, minus 1
  missed           reference boxes with no variant box (player lost)
  extra            variant boxes with no reference box (duplicates / ghosts)
The same is repeated with every 2nd and 3rd frame only (lower frame rate = larger motion
between frames), where camera compensation and the probabilistic update should matter more.
Writes outputs/ablations.csv and outputs/ablations.png.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detect import cached_detections, read_segment
from tracker import Tracker, iou_matrix
from hungarian import assign

CONFIGS = [
    ("full tracker", dict()),
    ("no JPDA (hard Hungarian update)", dict(use_jpda=False)),
    ("no appearance term", dict(terms=("iou", "mot", "conf"))),
    ("no confidence term", dict(terms=("iou", "mot", "app"))),
    ("IoU only (SORT-like cost)", dict(terms=("iou",))),
    ("motion only (Mahalanobis)", dict(terms=("mot",))),
    ("no camera compensation", dict(use_camera=False)),
]


def boxes_by_frame(T):
    """{frame: {track_id: box}} for the confirmed tracks of a finished tracker."""
    out = {}
    for t in T.all_tracks():
        for r in t.history:
            if r["state"] == "confirmed":
                out.setdefault(r["frame"], {})[t.id] = r["post"]
    return out


def compare(ref, hyp, frames):
    """ID switches / fragments / missed / extra of hyp against ref over the given frames."""
    last, seen = {}, {}
    sw = missed = extra = 0
    for f in frames:
        R, Hh = ref.get(f, {}), hyp.get(f, {})
        rid, hid = list(R), list(Hh)
        if rid and hid:
            I = iou_matrix(np.array([R[k] for k in rid]), np.array([Hh[k] for k in hid]))
            matches, um_r, um_h = assign(np.where(I >= 0.5, 1 - I, np.inf), 0.5)
        else:
            matches, um_r, um_h = [], list(range(len(rid))), list(range(len(hid)))
        missed += len(um_r); extra += len(um_h)
        for i, j in matches:
            r, h = rid[i], hid[j]
            if r in last and last[r] != h:
                sw += 1
            last[r] = h
            seen.setdefault(r, set()).add(h)
    frag = sum(len(v) - 1 for v in seen.values())
    n_ref = sum(len(ref.get(f, {})) for f in frames)
    return dict(id_switches=sw, fragments=frag, missed_pct=100 * missed / max(1, n_ref),
                extra_pct=100 * extra / max(1, n_ref))


def run_config(kw, frames, dets, start, end, stride):
    T = Tracker(**kw)
    for i in range(start, end + 1, stride):
        T.step(frames[i], i, dets.get(i, []))
    return T


def main():
    video = os.path.join(ROOT, "data", "104.mp4")
    start, end = 2236, 2395
    dets = cached_detections(video, start, end)
    frames = dict(read_segment(video, start, end))
    ref = boxes_by_frame(run_config({}, frames, dets, start, end, 1))
    rows = []
    for stride in (1, 2, 3):
        fr = list(range(start, end + 1, stride))
        for name, kw in CONFIGS:
            T = run_config(kw, frames, dets, start, end, stride)
            m = compare(ref, boxes_by_frame(T), fr)
            m.update(tracks_started=len(T.all_tracks()))
            rows.append(dict(stride=stride, config=name, **m))
            print(f"stride {stride}  {name:<34} " + "  ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                                                           for k, v in m.items()))
    out = os.path.join(ROOT, "outputs")
    with open(os.path.join(out, "ablations.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(rows, open(os.path.join(out, "ablations.json"), "w"), indent=1)

    names = [n for n, _ in CONFIGS]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    y = np.arange(len(names))[::-1]
    for a, s_ in zip(ax, (1, 2, 3)):
        rr = [r for r in rows if r["stride"] == s_]
        a.barh(y + 0.2, [r["id_switches"] for r in rr], 0.4, label="ID switches", color="#d62728")
        a.barh(y - 0.2, [r["fragments"] for r in rr], 0.4, label="fragments", color="#2f7ed8")
        for yy, r in zip(y, rr):
            a.text(r["id_switches"], yy + 0.2, f" {r['id_switches']}", va="center", fontsize=7)
            a.text(r["fragments"], yy - 0.2, f" {r['fragments']}", va="center", fontsize=7)
        a.set_title(f"every {'' if s_ == 1 else str(s_) + ('nd ' if s_ == 2 else 'rd ')}frame"
                    f" ({25 // s_ if s_ > 1 else 25} fps)", fontsize=9)
        a.grid(axis="x", alpha=0.3)
    ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=8); ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Disagreement with the checked reference tracks (lower is better)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ablations.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
