"""
run_video.py - run the three person detectors over a video segment
=================================================================
    python run_video.py --case A --show        (soccer, 104.mp4, frames 290-420)
    python run_video.py --case B --show        (kettlebell swing, KBswingFL.mp4)

For every frame of the segment:
  * GMM background subtraction (MOG2) -> raw mask (white = foreground, grey = shadow),
    cleaned mask (shadows removed, opening + closing) and candidate boxes from the
    connected components (yellow = kept, thin grey = rejected by the shape / pitch filters)
  * Viola-Jones Haar cascade (magenta)
  * YOLO11m, person class only (green, with confidence)
The four views are shown side by side (--show) and written to outputs/<case>/detections.mp4.
All boxes are saved in outputs/<case>/detections.json (YOLO with conf >= 0.05 so the
confidence threshold can be changed later without running YOLO again), and the frames
and masks of the evaluation frames are saved as images for the report.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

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

import detectors as D

ROOT = os.path.dirname(HERE)
COL = dict(gmm=(0, 220, 255), rej=(150, 150, 150), vj=(255, 0, 255), yolo=(0, 220, 0))


def read_segment(path, start, end, scale):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(start, end + 1):
        ok, f = cap.read()
        if not ok:
            break
        if scale != 1.0:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        yield i, f
    cap.release()


def draw(img, boxes, col, th=2, label=None, fmt="{:.2f}"):
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
        if label:
            cv2.putText(img, fmt.format(b[4]), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img


def title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def mask_view(raw):
    """MOG2 output as an image: white = foreground, grey = shadow, black = background."""
    return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)


def union_box(boxes):
    if not boxes:
        return []
    b = np.array(boxes)[:, :4]
    return [[float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()), 1.0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["A", "B"], required=True)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-vj", action="store_true", help="skip Viola-Jones (faster)")
    ap.add_argument("--no-yolo", action="store_true", help="skip YOLO (faster)")
    ap.add_argument("--yolo_conf", type=float, default=None, help="confidence threshold for display")
    args = ap.parse_args()

    C = D.CASES[args.case]
    out = os.path.join(ROOT, "outputs", args.case)
    os.makedirs(out, exist_ok=True)
    video = os.path.join(ROOT, "data", C["video"])
    gmm = D.GMMDetector(roi=D.pitch_mask if C.get("roi") == "pitch" else None, **C["gmm"])
    vj = None if args.no_vj else D.ViolaJonesDetector(**C["vj"])
    yolo = None if args.no_yolo else D.YoloDetector(conf=0.05, iou=C["yolo"]["iou"], imgsz=C["yolo"]["imgsz"])
    conf_show = C["yolo"]["conf"] if args.yolo_conf is None else args.yolo_conf

    print(f"== Case {args.case}: {C['name']}, frames {C['start']}-{C['end']}")
    det, vw = {}, None
    t0 = time.time()
    for i, f in read_segment(video, C["start"], C["end"], C["scale"]):
        g = gmm.apply(f)
        v = vj.detect(f) if vj else []
        y = yolo.detect(f) if yolo else []
        fg_frac = float((gmm.clean > 0).mean())
        det[i] = dict(gmm=g, gmm_union=union_box(g) if args.case == "B" else [], gmm_rejected=gmm.rejected,
                      vj=v, yolo=y, fg_fraction=fg_frac, shadow_fraction=float((gmm.raw == 127).mean()))

        # ---- the four panels -------------------------------------------------
        a = draw(f.copy(), gmm.rejected, COL["rej"], 1)
        draw(a, g, COL["gmm"], 2)
        if args.case == "B":
            draw(a, det[i]["gmm_union"], (0, 140, 255), 3)
        title(a, f"frame {i}  GMM boxes: {len(g)} (yellow) {'+ union (orange)' if args.case == 'B' else ''}")
        m = title(mask_view(gmm.raw), f"GMM raw mask  fg {100 * fg_frac:.1f}%  (grey = shadow)")
        vv = title(draw(f.copy(), v, COL["vj"], 2), f"Viola-Jones (Haar cascade): {len(v)}")
        ys = [b for b in y if b[4] >= conf_show]
        yy = title(draw(f.copy(), ys, COL["yolo"], 2, label=True), f"YOLO11m persons (conf >= {conf_show}): {len(ys)}")
        panel = np.vstack([np.hstack([a, m]), np.hstack([vv, yy])])
        s = min(1.0, 1600 / panel.shape[1])
        panel = cv2.resize(panel, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(os.path.join(out, "detections.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8,
                                 (panel.shape[1], panel.shape[0]))
        vw.write(panel)
        if i in C["eval_frames"]:
            cv2.imwrite(os.path.join(out, f"frame_{i}.png"), f)
            cv2.imwrite(os.path.join(out, f"gmm_raw_{i}.png"), gmm.raw)
            cv2.imwrite(os.path.join(out, f"gmm_clean_{i}.png"), gmm.clean)
            if gmm.roi_mask is not None:
                cv2.imwrite(os.path.join(out, f"roi_{i}.png"), gmm.roi_mask)
        if args.show:
            cv2.imshow(f"Case {args.case}: GMM | mask | Viola-Jones | YOLO", panel)
            if (cv2.waitKey(1) & 0xFF) == 27:
                args.show = False; cv2.destroyAllWindows()
        if (i - C["start"]) % 20 == 0:
            print(f"  frame {i}: GMM {len(g)}  VJ {len(v)}  YOLO {len(ys)}  fg {100 * fg_frac:.1f}%  "
                  f"({time.time() - t0:.0f}s)")
    vw.release()
    cv2.imwrite(os.path.join(out, "gmm_background.png"), gmm.background())
    with open(os.path.join(out, "detections.json"), "w") as fh:
        json.dump(dict(case=args.case, scale=C["scale"], frames=det), fh)
    if args.show:
        cv2.destroyAllWindows()
    print(f"Done in {time.time() - t0:.0f}s. Results in {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
