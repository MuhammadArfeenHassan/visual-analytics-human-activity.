"""
detect.py - YOLO person detections for a video segment (cached)
===============================================================
The tracker never calls a tracking function of Ultralytics: YOLO is used only as a
per-frame detector (model.predict on one image at a time, class "person" only).
Detections are cached in outputs/detections_<start>_<end>.json so the tracker and the
experiments can be re-run without running the network again.
    python detect.py --start 2236 --end 2395
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_segment(path, start, end):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(start, end + 1):
        ok, f = cap.read()
        if not ok:
            break
        yield i, f
    cap.release()


def load_yolo(weights="yolo11m.pt"):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("The 'ultralytics' package is missing:  python -m pip install -r requirements.txt")
    p = os.path.join(ROOT, "models", weights)
    return YOLO(p if os.path.exists(p) else weights)


def detect_segment(video, start, end, imgsz=1280, conf=0.05, iou=0.6, verbose=True):
    """Returns {frame: [[x1, y1, x2, y2, conf], ...]} for every frame of the segment."""
    model = load_yolo()
    out, t0 = {}, time.time()
    for i, f in read_segment(video, start, end):
        r = model.predict(f, imgsz=imgsz, conf=conf, iou=iou, classes=[0], verbose=False)[0]
        b = r.boxes
        out[i] = [[round(float(v), 1) for v in xy] + [round(float(c), 3)]
                  for xy, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]
        if verbose and (i - start) % 20 == 0:
            print(f"  YOLO frame {i}: {len(out[i])} boxes  ({time.time() - t0:.0f}s)")
    return out


def cached_detections(video, start, end, **kw):
    path = os.path.join(ROOT, "outputs", f"detections_{start}_{end}.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return {int(k): v for k, v in d.items()}
    print(f"Running YOLO on frames {start}-{end} (cached afterwards in {os.path.relpath(path, ROOT)}) ...")
    d = detect_segment(video, start, end, **kw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.join(ROOT, "data", "104.mp4"))
    ap.add_argument("--start", type=int, default=2236)
    ap.add_argument("--end", type=int, default=2395)
    a = ap.parse_args()
    d = cached_detections(a.video, a.start, a.end)
    print(f"{len(d)} frames, {sum(len(v) for v in d.values())} boxes")
