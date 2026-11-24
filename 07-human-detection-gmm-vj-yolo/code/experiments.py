"""
experiments.py - how each method reacts to its parameters and to the conditions
==============================================================================
    python experiments.py [--show]

  1. Haar-like features: integral image, the four basic feature types as response maps
     on a frame, and the features chosen by AdaBoost in the first stage of the full-body
     cascade                                                          -> haar_features.png
  2. GMM - shadows: MOG2 with shadow detection off / on (+ removed)    -> gmm_shadows.png
  3. GMM - background variation and learning: varThreshold / history sweep, and for the
     kettlebell video a two-pass model (background learnt over the whole clip first)
                                                                       -> gmm_params.csv
  4. GMM - camera motion: foreground area vs camera motion over the soccer segment
                                                                       -> gmm_camera_motion.png
  5. Viola-Jones parameters: cascade, scaleFactor, minNeighbors        -> vj_params.csv
  6. YOLO: confidence threshold and NMS IoU threshold                  -> yolo_conf_iou.png/.csv
Everything is written to outputs/experiments/.
"""
import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import detectors as D
import evaluate as E
from run_video import read_segment

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs", "experiments")


def wcsv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def frames_of(case):
    C = D.CASES[case]
    return list(read_segment(os.path.join(ROOT, "data", C["video"]), C["start"], C["end"], C["scale"]))


def score_A(boxes_by_frame, ann, rois):
    tp = fp = fn = 0
    for fs, bs in boxes_by_frame.items():
        a, b, c, _, _ = E.match(bs, ann["A"][str(fs)], roi=rois[fs], ignore=ann.get("A_ignore", {}).get(str(fs), []))
        tp += a; fp += b; fn += c
    return tp, fp, fn, tp / max(1, tp + fp), tp / max(1, tp + fn)


def score_B(union_by_frame, ann):
    v = [E.iou(u[0], ann["B"][str(fs)][0]) if u else 0.0 for fs, u in union_by_frame.items()]
    return float(np.mean(v))


def run_gmm(frames, case, eval_frames, two_pass=False, **kw):
    """Runs a GMM over the frames, returns boxes at the evaluation frames (and the detector)."""
    C = D.CASES[case]
    p = dict(C["gmm"]); p.update(kw)
    g = D.GMMDetector(roi=D.pitch_mask if C.get("roi") == "pitch" else None, **p)
    if two_pass:                                  # learn the background on the whole clip first
        for _, f in frames:
            g.apply(f)
        g.lr = 0.0                                # then freeze it and detect
    res = {}
    for i, f in frames:
        b = g.apply(f)
        if i in eval_frames:
            res[i] = b if case == "A" else (__import__("run_video").union_box(b))
    return res, g


# --------------------------------------------------------------------------
def haar_figure(frame_b, person_box):
    """Haar-like features = difference of pixel sums of adjacent rectangles, computed with
    4 look-ups in the integral image. Shows the response of each basic type on the frame."""
    g = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ii = cv2.integral(g)                                     # (H+1, W+1), ii[y, x] = sum of g[:y, :x]

    def rect(x, y, w, h):                                    # sum over a rectangle, for all (x, y) at once
        return ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]

    H, W = g.shape
    s = 12                                                   # half-size of the feature (pixels)
    ys, xs = np.mgrid[0:H - 2 * s, 0:W - 2 * s]
    feats = {
        "edge, vertical (left - right)": rect(xs, ys, s, 2 * s) - rect(xs + s, ys, s, 2 * s),
        "edge, horizontal (top - bottom)": rect(xs, ys, 2 * s, s) - rect(xs, ys + s, 2 * s, s),
        "line (centre - sides)": 3 * rect(xs + 2 * s // 3, ys, 2 * s // 3, 2 * s) - rect(xs, ys, 2 * s, 2 * s),
        "four-rectangle (diagonal)": (rect(xs, ys, s, s) + rect(xs + s, ys + s, s, s)
                                      - rect(xs + s, ys, s, s) - rect(xs, ys + s, s, s)),
    }
    # AdaBoost's choice: the rectangles of the first stage of the full-body cascade (14 x 28 window)
    root = ET.parse(D.cascade_path("haarcascade_fullbody.xml")).getroot()
    casc = root.find("haarcascade_fullbody") if root.find("haarcascade_fullbody") is not None else root[0]
    stages = casc.find("stages")
    features = casc.find("features")
    feat_rects = []
    for f in features:
        rs = []
        for r in f.find("rects"):
            v = r.text.split()
            rs.append(tuple(float(t) for t in v[:4]) + (float(v[4]),))
        feat_rects.append(rs)
    first = [int(n.find("internalNodes").text.split()[2]) for n in stages[0].find("weakClassifiers")]
    n_stages = len(stages)
    n_weak = sum(len(st.find("weakClassifiers")) for st in stages)

    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.1, 1, 1, 1, 1, 1], height_ratios=[1, 4.2])
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.set_title(f"stage 1 of the full-body cascade\n({len(first)} of {n_weak} features, {n_stages} stages)", fontsize=8)
    ax0.set_xlim(0, 14); ax0.set_ylim(28, 0); ax0.set_aspect("equal")
    ax0.add_patch(plt.Rectangle((0, 0), 14, 28, fc="#dddddd", ec="k"))
    cmap = plt.cm.tab10
    for k, fi in enumerate(first):
        for (x, y, w, h, wt) in feat_rects[fi]:
            ax0.add_patch(plt.Rectangle((x + 0.08 * k, y + 0.08 * k), w, h, fill=wt > 0, alpha=0.35 if wt > 0 else 1,
                                        ec=cmap(k % 10), fc=cmap(k % 10), lw=1.5))
    ax0.set_xticks([]); ax0.set_yticks([])
    x1, y1, x2, y2 = map(int, person_box)
    xa, xb = max(0, x1 - 40), x2 + 40
    axp = fig.add_subplot(gs[:, 1])
    axp.imshow(cv2.cvtColor(frame_b[y1:y2, xa:xb], cv2.COLOR_BGR2RGB)); axp.axis("off")
    axp.set_title("person (frame 25)", fontsize=8)
    sketches = [[(0, 0, 1, 2, 1), (1, 0, 1, 2, -1)], [(0, 0, 2, 1, 1), (0, 1, 2, 1, -1)],
                [(0, 0, 2 / 3, 2, -1), (2 / 3, 0, 2 / 3, 2, 1), (4 / 3, 0, 2 / 3, 2, -1)],
                [(0, 0, 1, 1, 1), (1, 1, 1, 1, 1), (1, 0, 1, 1, -1), (0, 1, 1, 1, -1)]]
    for k, (name, R) in enumerate(feats.items()):
        ax = fig.add_subplot(gs[0, 2 + k])
        ax.set_xlim(0, 2); ax.set_ylim(2, 0); ax.set_aspect("equal"); ax.axis("off")
        for (x, y, w, h, sg) in sketches[k]:
            ax.add_patch(plt.Rectangle((x, y), w, h, fc="white" if sg > 0 else "black", ec="gray"))
        ax.set_title(name, fontsize=8)
        ax2 = fig.add_subplot(gs[1, 2 + k])
        full = np.zeros_like(g); full[s:s + R.shape[0], s:s + R.shape[1]] = R
        v = np.percentile(np.abs(R), 99)
        ax2.imshow(full[y1:y2, xa:xb], cmap="RdBu_r", vmin=-v, vmax=v); ax2.axis("off")
    fig.text(0.6, 0.01, "Top: feature = sum(white) - sum(black). Bottom: its value at every position "
             "(red = white part brighter, blue = darker), from the integral image.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, "haar_features.png"), dpi=130); plt.close(fig)
    return n_stages, n_weak, len(first)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ann = json.load(open(os.path.join(ROOT, "data", "annotations.json")))
    FA, FB = frames_of("A"), frames_of("B")
    EA, EB = D.CASES["A"]["eval_frames"], D.CASES["B"]["eval_frames"]
    frame = {("A", i): f for i, f in FA if i in EA}
    frame.update({("B", i): f for i, f in FB if i in EB})
    rois = {i: D.pitch_mask(frame[("A", i)]) for i in EA}
    summ = {}

    # 1. Haar features ---------------------------------------------------------
    ns, nw, nf = haar_figure(frame[("B", 25)], ann["B"]["25"][0])
    summ["haar"] = dict(stages=ns, weak_classifiers=nw, first_stage=nf)
    print(f"1. Haar: full-body cascade has {ns} stages / {nw} features; stage 1 uses {nf}")

    # 2. shadows ---------------------------------------------------------------
    rows = []
    figs = []
    for case, frames, ev, fshow in (("B", FB, EB, 40), ("A", FA, EA, 345)):
        for mode in ("off", "on_kept", "on_removed"):
            C = D.CASES[case]
            g = D.GMMDetector(roi=D.pitch_mask if C.get("roi") == "pitch" else None,
                              detect_shadows=(mode != "off"), **C["gmm"])
            res, raw_show = {}, None
            for i, f in frames:
                if mode == "on_kept":       # shadows counted as foreground
                    rawm = g.bs.apply(f)
                    g.raw = rawm
                    fg = np.where(rawm > 0, 255, 0).astype(np.uint8)
                    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, g.k_open), cv2.MORPH_CLOSE, g.k_close)
                    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
                    roi = g.roi(f) if g.roi else None
                    b = [[int(x), int(y), int(x + w), int(y + h), float(a)] for x, y, w, h, a in st[1:]
                         if a >= g.min_area and a <= g.max_area_frac * fg.size and g.aspect[0] <= h / max(w, 1) <= g.aspect[1]
                         and a / (w * h) >= g.min_fill and (roi is None or roi[min(y + h - 1, fg.shape[0] - 1), min(x + w // 2, fg.shape[1] - 1)] > 0)]
                else:
                    b = g.apply(f)
                if i in ev:
                    res[i] = b if case == "A" else __import__("run_video").union_box(b)
                if i == fshow:
                    raw_show = g.raw.copy()
            if case == "A":
                tp, fp, fn, P, Rr = score_A(res, ann, rois)
                rows.append(dict(case=case, shadows=mode, TP=tp, FP=fp, FN=fn, precision=P, recall=Rr, mean_iou_B=""))
            else:
                rows.append(dict(case=case, shadows=mode, TP="", FP="", FN="", precision="", recall="",
                                 mean_iou_B=score_B(res, ann)))
            if mode != "on_removed":
                figs.append((case, mode, raw_show, frame[(case, fshow)] if (case, fshow) in frame else None))
    wcsv("gmm_shadows.csv", rows)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    for k, (case, mode, rm, _) in enumerate(figs):
        sl = (slice(0, 540), slice(250, 650)) if case == "B" else (slice(150, 450), slice(380, 980))
        v = rm[sl]
        ax[k].imshow(v, cmap="gray", vmin=0, vmax=255)
        ax[k].set_title(f"{'kettlebell' if case == 'B' else 'soccer'}: shadow detection {'off' if mode == 'off' else 'on'}"
                        f" ({100 * (v == 127).mean():.1f}% grey)", fontsize=8)
        ax[k].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gmm_shadows.png"), dpi=130); plt.close(fig)
    print("2. shadows:", [(r["case"], r["shadows"], r["recall"] or r["mean_iou_B"]) for r in rows])

    # 3. GMM parameters / background learning ------------------------------------
    rows = []
    for vt in (8, 16, 25, 50, 100):
        for hist in (50, 200, 500):
            resA, _ = run_gmm(FA, "A", EA, var_threshold=vt, history=hist)
            tp, fp, fn, P, Rr = score_A(resA, ann, rois)
            resB, _ = run_gmm(FB, "B", EB, var_threshold=vt, history=min(hist, 200))
            rows.append(dict(var_threshold=vt, history=hist, A_TP=tp, A_FP=fp, A_FN=fn, A_precision=P, A_recall=Rr,
                             B_mean_iou=score_B(resB, ann)))
    resB2, gb = run_gmm(FB, "B", EB, two_pass=True)
    rows.append(dict(var_threshold="default", history="two-pass (B)", A_TP="", A_FP="", A_FN="", A_precision="",
                     A_recall="", B_mean_iou=score_B(resB2, ann)))
    cv2.imwrite(os.path.join(OUT, "kb_background_two_pass.png"), gb.background())
    wcsv("gmm_params.csv", rows)
    print("3. GMM params done; two-pass B IoU", round(rows[-1]["B_mean_iou"], 3))

    # 4. camera motion ------------------------------------------------------------
    det = json.load(open(os.path.join(ROOT, "outputs", "A", "detections.json")))["frames"]
    idx = [i for i, _ in FA]
    grays = [cv2.cvtColor(cv2.resize(f, (640, 360)), cv2.COLOR_BGR2GRAY).astype(np.float32) for _, f in FA]
    mot = [0.0] + [2 * float(np.hypot(*cv2.phaseCorrelate(grays[k - 1], grays[k])[0])) for k in range(1, len(grays))]
    # zoom: scale change estimated with ECC (affine) between successive frames
    zoom = [0.0]
    for k in range(1, len(grays)):
        W = np.eye(2, 3, dtype=np.float32)
        try:
            _, W = cv2.findTransformECC(grays[k - 1], grays[k], W, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4), None, 5)
            zoom.append(100 * (np.sqrt(abs(np.linalg.det(W[:, :2]))) - 1))
        except cv2.error:
            zoom.append(np.nan)
    fgf = [100 * det[str(i)]["fg_fraction"] for i in idx]
    ng = [len(det[str(i)]["gmm"]) for i in idx]
    fig, ax = plt.subplots(3, 1, figsize=(9, 5.4), sharex=True)
    ax[0].plot(idx, mot, c="#555"); ax[0].set_ylabel("pan (px/frame)")
    ax[0].plot(idx, [abs(z) * 6.4 for z in zoom], c="#d62728", label="zoom (x 6.4 = px at the frame edge)")
    ax[0].legend(fontsize=7)
    ax[1].plot(idx, fgf, c="#1f77b4"); ax[1].set_ylabel("foreground %")
    ax[2].plot(idx, ng, c="#2ca02c", label="GMM boxes")
    ax[2].plot(idx, [sum(b[4] >= 0.25 for b in det[str(i)]["yolo"]) for i in idx], c="#9467bd", label="YOLO persons")
    ax[2].set_ylabel("boxes"); ax[2].legend(fontsize=7); ax[2].set_xlabel("frame")
    for a in ax:
        a.grid(alpha=0.3)
        a.axvspan(290, 300, color="#eeeeee")
    ax[0].set_title("Soccer: the GMM learns for ~10 frames (grey), works while the camera is still, "
                    "and breaks when the camera zooms", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gmm_camera_motion.png"), dpi=130); plt.close(fig)
    still = [k for k, i in enumerate(idx) if 310 <= i <= 380]
    moving = [k for k, i in enumerate(idx) if i >= 395]
    summ["camera"] = dict(fg_still=float(np.mean([fgf[k] for k in still])), fg_moving=float(np.mean([fgf[k] for k in moving])),
                          zoom_still=float(np.nanmean([abs(zoom[k]) for k in still])),
                          zoom_moving=float(np.nanmean([abs(zoom[k]) for k in moving])),
                          pan_still=float(np.mean([mot[k] for k in still])), pan_moving=float(np.mean([mot[k] for k in moving])))
    # a clearly panning shot of the same match (frames 2690-2780, camera follows a counter-attack)
    pan = list(read_segment(os.path.join(ROOT, "data", "104.mp4"), 2690, 2780, 1.0))
    g = D.GMMDetector(roi=D.pitch_mask, **D.CASES["A"]["gmm"])
    pg = [cv2.cvtColor(cv2.resize(f, (640, 360)), cv2.COLOR_BGR2GRAY).astype(np.float32) for _, f in pan]
    fg_pan, sp_pan = [], []
    for k, (i, f) in enumerate(pan):
        b = g.apply(f)
        fg_pan.append(100 * float((g.clean > 0).mean()))
        if k:
            sp_pan.append(2 * float(np.hypot(*cv2.phaseCorrelate(pg[k - 1], pg[k])[0])))
        if i == 2760:
            ex = np.hstack([f, cv2.cvtColor(g.raw, cv2.COLOR_GRAY2BGR)])
            for bx in b:
                cv2.rectangle(ex, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 220, 255), 2)
            cv2.putText(ex, f"frame {i}: camera pans {sp_pan[-1]:.0f} px/frame - GMM boxes: {len(b)}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(OUT, "gmm_pan_example.jpg"), cv2.resize(ex, None, fx=0.5, fy=0.5),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    summ["camera"].update(pan_clip_speed=float(np.mean(sp_pan[20:])), pan_clip_fg=float(np.mean(fg_pan[20:])))
    print("4. camera:", {k: round(v, 3) for k, v in summ["camera"].items()})

    # 5. Viola-Jones parameters --------------------------------------------------------
    rows = []
    for casc in ("haarcascade_fullbody.xml", "haarcascade_upperbody.xml", "haarcascade_lowerbody.xml"):
        for sf in (1.05, 1.1, 1.2):
            for mn in (1, 2, 4):
                pa = dict(D.CASES["A"]["vj"]); pa.update(cascade=casc, scale_factor=sf, min_neighbors=mn)
                vj = D.ViolaJonesDetector(**pa)
                tp, fp, fn, P, Rr = score_A({i: vj.detect(frame[("A", i)]) for i in EA}, ann, rois)
                pb = dict(D.CASES["B"]["vj"]); pb.update(cascade=casc, scale_factor=sf, min_neighbors=mn)
                vjb = D.ViolaJonesDetector(**pb)
                ious, nd = [], []
                for i in EB:
                    bs = vjb.detect(frame[("B", i)])
                    nd.append(len(bs))
                    ious.append(max([E.iou(b, ann["B"][str(i)][0]) for b in bs], default=0.0))
                rows.append(dict(cascade=casc.replace("haarcascade_", "").replace(".xml", ""), scale_factor=sf,
                                 min_neighbors=mn, A_TP=tp, A_FP=fp, A_FN=fn, A_precision=P, A_recall=Rr,
                                 B_detections_per_frame=float(np.mean(nd)), B_best_iou=float(np.mean(ious))))
        print("5. VJ", casc, "done")
    wcsv("vj_params.csv", rows)

    # 6. YOLO confidence and IoU (NMS) thresholds ---------------------------------------
    yolo = D.YoloDetector(imgsz=D.CASES["A"]["yolo"]["imgsz"])
    yb = D.YoloDetector(imgsz=D.CASES["B"]["yolo"]["imgsz"])
    rows = []
    for nms in (0.3, 0.5, 0.7, 0.9):
        rawA = {i: yolo.detect(frame[("A", i)], conf=0.01, iou=nms) for i in EA}
        rawB = {i: yb.detect(frame[("B", i)], conf=0.01, iou=nms) for i in EB}
        for conf in (0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
            tp, fp, fn, P, Rr = score_A({i: [b for b in rawA[i] if b[4] >= conf] for i in EA}, ann, rois)
            nb = [len([b for b in rawB[i] if b[4] >= conf]) for i in EB]
            ib = [max([E.iou(b, ann["B"][str(i)][0]) for b in rawB[i] if b[4] >= conf], default=0.0) for i in EB]
            rows.append(dict(nms_iou=nms, conf=conf, A_TP=tp, A_FP=fp, A_FN=fn, A_precision=P, A_recall=Rr,
                             A_detections=tp + fp, B_boxes_per_frame=float(np.mean(nb)), B_best_iou=float(np.mean(ib))))
        print("6. YOLO nms", nms, "done")
    wcsv("yolo_conf_iou.csv", rows)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for nms, c in zip((0.3, 0.5, 0.7, 0.9), ("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728")):
        rr = [r for r in rows if r["nms_iou"] == nms]
        ax[0].plot([r["conf"] for r in rr], [r["A_precision"] for r in rr], "o-", c=c, label=f"NMS IoU {nms}")
        ax[1].plot([r["conf"] for r in rr], [r["A_recall"] for r in rr], "o-", c=c)
        ax[2].plot([r["conf"] for r in rr], [r["B_boxes_per_frame"] for r in rr], "o-", c=c)
    for a, t in zip(ax, ["soccer: precision", "soccer: recall", "kettlebell: boxes per frame (1 is right)"]):
        a.set_xlabel("confidence threshold"); a.set_title(t, fontsize=9); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "yolo_conf_iou.png"), dpi=130); plt.close(fig)
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    if args.show:
        for f in ("haar_features.png", "gmm_shadows.png", "gmm_camera_motion.png", "yolo_conf_iou.png"):
            im = cv2.imread(os.path.join(OUT, f))
            s = min(1.0, 1500 / im.shape[1])
            cv2.imshow("Experiments", cv2.resize(im, None, fx=s, fy=s))
            cv2.waitKey(4000)
        cv2.destroyAllWindows()
    print("Done. Results in", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
