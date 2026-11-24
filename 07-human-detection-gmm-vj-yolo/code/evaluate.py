"""
evaluate.py - quantitative comparison against the hand-made ground truth
========================================================================
    python evaluate.py            (after run_video.py --case A and --case B)

Ground truth: data/annotations.json (made with annotate.py), 4 frames per video.
  Case A (soccer): every person on the playing surface (players, goalkeepers, referee)
     is annotated. The crowd in the stands is not (hundreds of tiny heads): a detection
     whose foot point is outside the pitch region is ignored - neither TP nor FP - for
     all three methods alike ("don't care" region, as in pedestrian benchmarks). The few
     pitch-side people (photographers, stewards) are marked "ignore" in the same way.
     A detection is a true positive if IoU >= 0.5 with a not-yet-matched ground-truth box
     (greedy matching, highest score first). Unmatched detections = FP, unmatched people = FN.
     Precision = TP / (TP + FP), Recall = TP / (TP + FN).
  Case B (one person): IoU between the ground-truth box and the method's person box:
     GMM = union of all foreground boxes (the body falls apart into several blobs),
     Viola-Jones = strongest detection, YOLO = most confident detection (0 if none).

Writes outputs/metrics_A.csv, metrics_B.csv and the comparison figures compare_A_<f>.jpg,
compare_B_<f>.jpg (original | raw GMM mask | cleaned mask | GMM boxes | Viola-Jones | YOLO).
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2
import numpy as np

import detectors as D

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")
METHODS = [("gmm", "GMM"), ("vj", "Viola-Jones"), ("yolo", "YOLO")]
YOLO_CONF = {"A": D.CASES["A"]["yolo"]["conf"], "B": D.CASES["B"]["yolo"]["conf"]}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def in_roi(b, roi):
    if roi is None:
        return True
    x = int(np.clip((b[0] + b[2]) / 2, 0, roi.shape[1] - 1)); y = int(np.clip(b[3] - 1, 0, roi.shape[0] - 1))
    return roi[y, x] > 0


def match(dets, gts, thr=0.5, roi=None, ignore=()):
    """Greedy matching. Returns TP, FP, FN, list of (det, matched?) and matched GT flags.
    Unmatched detections in the stands (foot point outside roi) or on a pitch-side person
    marked 'ignore' (IoU >= 0.3) count neither as TP nor as FP."""
    dets = sorted(dets, key=lambda d: -d[4])
    used = [False] * len(gts)
    tp = fp = 0
    flags = []
    for d in dets:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(d, g)
                if v > best:
                    best, bj = v, j
        if best >= thr:
            used[bj] = True; tp += 1; flags.append((d, True))
        elif in_roi(d, roi) and not any(iou(d, g) >= 0.3 for g in ignore):
            fp += 1; flags.append((d, False))
        else:
            flags.append((d, None))                    # ignored (in the stands)
    return tp, fp, len(gts) - sum(used), flags, used


def merged_blobs(dets, gts):
    """Number of detections that contain the centres of two or more people (occlusion merges)."""
    n = 0
    for d in dets:
        c = sum(1 for g in gts if d[0] <= (g[0] + g[2]) / 2 <= d[2] and d[1] <= (g[1] + g[3]) / 2 <= d[3])
        n += c >= 2
    return n


def method_boxes(det, m, case, conf=None):
    if m == "yolo":
        c = YOLO_CONF[case] if conf is None else conf
        return [b for b in det["yolo"] if b[4] >= c]
    if m == "gmm" and case == "B":
        return det["gmm_union"]
    return det[m]


def person_box(det, m, case):
    """Case B: the single box each method reports for the athlete."""
    bs = method_boxes(det, m, case)
    if not bs:
        return None
    if m == "vj":
        return max(bs, key=lambda b: (b[4], (b[2] - b[0]) * (b[3] - b[1])))
    return max(bs, key=lambda b: b[4])


# --------------------------------------------------------------------------
def panel(img, text, w):
    img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def boxes_img(f, boxes, col, gts=None, flags=None, label=False):
    o = f.copy()
    for g in gts or []:
        cv2.rectangle(o, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (255, 255, 255), 1)
    items = flags if flags is not None else [(b, True) for b in boxes]
    for b, ok in items:
        c = col if ok is not False else (0, 0, 255)            # red = false positive
        if ok is None:
            c = (140, 140, 140)                                # ignored (outside the pitch)
        cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2)
        if label:
            cv2.putText(o, f"{b[4]:.2f}", (int(b[0]), int(b[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
    return o


def crop_to(gts, shape, pad=60, aspect=16 / 9):
    g = np.array(gts)
    x0, y0 = g[:, 0].min() - pad, g[:, 1].min() - pad
    x1, y1 = g[:, 2].max() + pad, g[:, 3].max() + pad
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        d = (h * aspect - w) / 2; x0 -= d; x1 += d
    else:
        d = (w / aspect - h) / 2; y0 -= d; y1 += d
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    return x0, y0, min(shape[1], int(x1)), min(shape[0], int(y1))


def main():
    ann = json.load(open(os.path.join(ROOT, "data", "annotations.json")))
    summary = {}
    for case in ("A", "B"):
        dpath = os.path.join(OUT, case, "detections.json")
        if not os.path.exists(dpath):
            print(f"skip case {case}: run  python run_video.py --case {case}  first"); continue
        dets = json.load(open(dpath))["frames"]
        rows = []
        for fs in D.CASES[case]["eval_frames"]:
            det = dets[str(fs)]
            gts = ann[case][str(fs)]
            f = cv2.imread(os.path.join(OUT, case, f"frame_{fs}.png"))
            roi = cv2.imread(os.path.join(OUT, case, f"roi_{fs}.png"), 0) if case == "A" else None
            raw = cv2.imread(os.path.join(OUT, case, f"gmm_raw_{fs}.png"), 0)
            clean = cv2.imread(os.path.join(OUT, case, f"gmm_clean_{fs}.png"), 0)
            pans = {}
            for m, name in METHODS:
                bs = method_boxes(det, m, case)
                if case == "A":
                    tp, fp, fn, flags, _ = match(bs, gts, roi=roi, ignore=ann.get("A_ignore", {}).get(str(fs), []))
                    rows.append(dict(frame=fs, method=name, people=len(gts), TP=tp, FP=fp, FN=fn,
                                     precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                                     merged_boxes=merged_blobs(bs, gts)))
                    pans[m] = boxes_img(f, bs, {"gmm": (0, 220, 255), "vj": (255, 0, 255), "yolo": (0, 220, 0)}[m],
                                        gts, flags, label=(m == "yolo"))
                    if m == "gmm":
                        pans["gmm"] = boxes_img(pans["gmm"], det["gmm_rejected"], (150, 150, 150))
                        pans["gmm"] = boxes_img(f, bs, (0, 220, 255), gts, flags)
                    txt = f"TP {tp} FP {fp} FN {fn}"
                else:
                    pb = person_box(det, m, case)
                    v = iou(pb, gts[0]) if pb is not None else 0.0
                    rows.append(dict(frame=fs, method=name, iou=v, detections=len(method_boxes(det, m, case))))
                    shown = method_boxes(det, "gmm", case) if m == "gmm" else method_boxes(det, m, case)
                    o = boxes_img(f, det["gmm"] if m == "gmm" else shown,
                                  {"gmm": (0, 220, 255), "vj": (255, 0, 255), "yolo": (0, 220, 0)}[m], gts, label=(m == "yolo"))
                    if m == "gmm" and pb is not None:
                        cv2.rectangle(o, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (0, 140, 255), 3)
                    pans[m] = o
                    txt = f"IoU {v:.2f}"
                pans[m + "_txt"] = txt
            # comparison figure: same frame, all methods
            if case == "A":
                x0, y0, x1, y1 = crop_to(gts, f.shape)
            else:
                x0, y0, x1, y1 = 200, 0, 680, 540
            cr = lambda im: im[y0:y1, x0:x1]
            W = 520
            raw_c = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            clean_c = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            if roi is not None:          # show the pitch region used to ignore the stands
                cnt, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(clean_c, cnt, -1, (255, 160, 0), 2)
            tiles = [panel(cr(f), f"frame {fs}: original (white = ground truth)" if case == "A" else f"frame {fs}: original",
                           W),
                     panel(cr(raw_c), "GMM raw mask (grey = shadow)", W),
                     panel(cr(clean_c), "GMM after post-processing", W),
                     panel(cr(pans["gmm"]), "GMM candidate boxes  " + pans["gmm_txt"], W),
                     panel(cr(pans["vj"]), "Viola-Jones  " + pans["vj_txt"], W),
                     panel(cr(pans["yolo"]), "YOLO11m  " + pans["yolo_txt"], W)]
            h = min(t.shape[0] for t in tiles)
            tiles = [t[:h] for t in tiles]
            sep = lambda t: np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255)
            grid = np.vstack([np.hstack([sep(t) for t in tiles[:3]]), np.hstack([sep(t) for t in tiles[3:]])])
            cv2.imwrite(os.path.join(OUT, f"compare_{case}_{fs}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # totals
        keys = list(rows[0].keys())
        if case == "A":
            for _, name in METHODS:
                rr = [r for r in rows if r["method"] == name]
                tp, fp, fn = (sum(r[k] for r in rr) for k in ("TP", "FP", "FN"))
                rows.append(dict(frame="all", method=name, people=sum(r["people"] for r in rr), TP=tp, FP=fp, FN=fn,
                                 precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                                 merged_boxes=sum(r["merged_boxes"] for r in rr)))
            summary[case] = {r["method"]: dict(TP=r["TP"], FP=r["FP"], FN=r["FN"], P=round(r["precision"], 3),
                                               R=round(r["recall"], 3)) for r in rows if r["frame"] == "all"}
        else:
            for _, name in METHODS:
                rr = [r for r in rows if r["method"] == name]
                rows.append(dict(frame="mean", method=name, iou=float(np.mean([r["iou"] for r in rr])),
                                 detections=float(np.mean([r["detections"] for r in rr]))))
            summary[case] = {r["method"]: round(r["iou"], 3) for r in rows if r["frame"] == "mean"}
        with open(os.path.join(OUT, f"metrics_{case}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"\nCase {case}:")
        for r in rows:
            print("  " + "  ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in r.items()))
    json.dump(summary, open(os.path.join(OUT, "metrics_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
