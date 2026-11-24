"""
detectors.py - the three person detectors compared in this assignment
=====================================================================
  GMMDetector        background subtraction with a Gaussian Mixture Model per pixel
                     (OpenCV MOG2, Zivkovic 2004) + shadow removal, morphology and
                     connected components -> candidate boxes
  ViolaJonesDetector Haar-like features + AdaBoost cascade (OpenCV's pretrained
                     full-body / upper-body cascades, Viola & Jones 2001)
  YoloDetector       Ultralytics YOLO11 pretrained on COCO, person class only

Every detector returns a list of boxes [x1, y1, x2, y2, score] in the coordinates of
the frame that was passed in.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")

# case-specific settings (the soccer players are ~30-90 px tall, the athlete ~1500 px in 4K)
CASES = {
    "A": dict(name="Soccer (104.mp4)", video="104.mp4", start=290, end=420, scale=1.0,
              gmm=dict(history=200, var_threshold=25, min_area=60, open_k=3, close_k=7, max_area_frac=0.05,
                       aspect=(0.6, 5.0), min_fill=0.2, min_wh=(8, 20)), roi="pitch",
              vj=dict(cascade="haarcascade_fullbody.xml", upscale=2.0, scale_factor=1.05, min_neighbors=2,
                      min_size=(14, 28)),
              yolo=dict(imgsz=1280, conf=0.25, iou=0.7),
              eval_frames=[320, 345, 370, 400]),
    "B": dict(name="Kettlebell swing (KBswingFL.mp4)", video="KBswingFL.mp4", start=0, end=62, scale=0.25,
              gmm=dict(history=60, var_threshold=16, min_area=150, open_k=3, close_k=15, max_area_frac=0.9,
                       aspect=(0.2, 10.0), min_fill=0.05), roi=None,
              vj=dict(cascade="haarcascade_fullbody.xml", upscale=1.0, scale_factor=1.05, min_neighbors=3,
                      min_size=(60, 120)),
              yolo=dict(imgsz=640, conf=0.25, iou=0.7),
              eval_frames=[10, 25, 40, 55]),
}


def pitch_mask(frame):
    """Region of interest for the soccer case: the grass (green hue). The largest green
    region is kept and its holes (the players standing on it) are filled, so a player's
    foot point lies inside it, while the stands and the advertising boards do not."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 40, 25), (85, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))    # bridge the white pitch lines
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    # fill holes: everything not reachable from the image border through non-grass
    inv = cv2.copyMakeBorder(255 - m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    ff = inv.copy()
    cv2.floodFill(ff, None, (0, 0), 0)
    return cv2.bitwise_or(m, ff[1:-1, 1:-1])


# --------------------------------------------------------------------------
# 1. Background subtraction with a GMM
# --------------------------------------------------------------------------
class GMMDetector:
    """MOG2 keeps K Gaussians per pixel (colour mean, variance, weight). A pixel that does
    not fit the Gaussians that explain the background (the heaviest ones whose weights add
    up to 1 - cf) is foreground (255). With detectShadows=True, a pixel that is a darker
    version of the background colour (same chromaticity, lower brightness) is labelled
    shadow (127) instead.

    Post-processing:  remove shadows (keep 255 only) -> opening (remove speckle noise)
    -> closing (fill holes, join the parts of one body) -> connected components with an
    area filter -> one candidate box per component."""

    def __init__(self, history=200, var_threshold=16, detect_shadows=True, min_area=40, open_k=3,
                 close_k=7, max_area_frac=0.5, learning_rate=-1, aspect=(0.5, 6.0), min_fill=0.15, min_wh=(1, 1), roi=None):
        self.bs = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold,
                                                     detectShadows=detect_shadows)
        self.min_area, self.max_area_frac = min_area, max_area_frac
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        self.lr = learning_rate
        self.aspect, self.min_fill = aspect, min_fill      # person-like shape: h/w range, area/box-area
        self.min_wh = min_wh                               # smallest plausible person (w, h) in pixels
        self.roi = roi                                     # optional function frame -> mask of allowed area
        self.raw = self.clean = self.roi_mask = None

    def apply(self, frame):
        raw = self.bs.apply(frame, learningRate=self.lr)          # 0 bg, 127 shadow, 255 fg
        fg = np.where(raw == 255, 255, 0).astype(np.uint8)        # drop shadows
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        self.roi_mask = self.roi(frame) if self.roi is not None else None
        boxes, rejected = [], []
        amax = self.max_area_frac * fg.size
        for i in range(1, n):
            x, y, w, h, a = st[i]
            ok = self.min_area <= a <= amax and w >= self.min_wh[0] and h >= self.min_wh[1]   # size
            ok &= self.aspect[0] <= h / max(w, 1) <= self.aspect[1]     # upright, not a line
            ok &= a / float(w * h) >= self.min_fill                     # solid blob, not a thin outline
            if ok and self.roi_mask is not None:                         # foot point inside the region of interest
                ok &= self.roi_mask[min(y + h - 1, fg.shape[0] - 1), min(x + w // 2, fg.shape[1] - 1)] > 0
            (boxes if ok else rejected).append([int(x), int(y), int(x + w), int(y + h), float(a)])
        self.raw, self.clean, self.rejected = raw, fg, rejected
        return boxes

    def background(self):
        return self.bs.getBackgroundImage()


# --------------------------------------------------------------------------
# 2. Viola-Jones
# --------------------------------------------------------------------------
def cascade_path(name):
    for d in (MODELS, getattr(cv2.data, "haarcascades", "") if hasattr(cv2, "data") else ""):
        p = os.path.join(d, name)
        if d and os.path.exists(p):
            return p
    sys.exit(f"Haar cascade {name} not found (expected in {MODELS}).")


class ViolaJonesDetector:
    """Sliding window over an image pyramid; each window goes through a cascade of
    boosted stages of Haar-like features computed in O(1) with the integral image.
    Most windows are rejected by the first, cheap stages. Overlapping hits are grouped
    (minNeighbors); the score returned is the number of grouped raw hits."""

    def __init__(self, cascade="haarcascade_fullbody.xml", upscale=1.0, scale_factor=1.05, min_neighbors=3,
                 min_size=(14, 28)):
        self.clf = cv2.CascadeClassifier(cascade_path(cascade))
        if self.clf.empty():
            sys.exit(f"Could not load {cascade}")
        self.up, self.sf, self.mn, self.ms = upscale, scale_factor, min_neighbors, tuple(min_size)

    def detect(self, frame):
        g = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if self.up != 1.0:
            g = cv2.resize(g, None, fx=self.up, fy=self.up, interpolation=cv2.INTER_LINEAR)
        rects, levels, weights = self.clf.detectMultiScale3(g, scaleFactor=self.sf, minNeighbors=self.mn,
                                                             minSize=self.ms, outputRejectLevels=True)
        boxes = []
        for (x, y, w, h), wt in zip(rects, np.ravel(weights) if len(rects) else []):
            boxes.append([float(x / self.up), float(y / self.up), float((x + w) / self.up), float((y + h) / self.up), float(wt)])
        return boxes


# --------------------------------------------------------------------------
# 3. YOLO
# --------------------------------------------------------------------------
class YoloDetector:
    """Pretrained YOLO11 (COCO); classes=[0] keeps persons only. conf = minimum score,
    iou = Non-Maximum-Suppression threshold (boxes overlapping more than this with a
    higher-scoring box are removed)."""

    def __init__(self, weights="yolo11m.pt", imgsz=640, conf=0.25, iou=0.7):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("The 'ultralytics' package is missing: python -m pip install -r requirements.txt")
        p = os.path.join(MODELS, weights)
        self.model = YOLO(p if os.path.exists(p) else weights)
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    def detect(self, frame, conf=None, iou=None):
        r = self.model(frame, imgsz=self.imgsz, conf=self.conf if conf is None else conf,
                       iou=self.iou if iou is None else iou, classes=[0], verbose=False)[0]
        b = r.boxes
        if len(b) == 0:
            return []
        return [list(map(float, xy)) + [float(c)] for xy, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]
