"""
viz.py - drawing helpers: detections, predictions (with uncertainty), trajectories, final tracks
"""
import colorsys

import cv2
import numpy as np


def colour(tid):
    h = (tid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(255 * b), int(255 * g), int(255 * r)


def label(img, text, org, col, scale=0.45):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y), col, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def title(img, text, scale=0.6):
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def dashed_rect(img, b, col, th=1, dash=6):
    x1, y1, x2, y2 = [int(v) for v in b[:4]]
    for (a, c) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        L = int(np.hypot(c[0] - a[0], c[1] - a[1]))
        for s in range(0, L, 2 * dash):
            p = (a[0] + (c[0] - a[0]) * s / max(L, 1), a[1] + (c[1] - a[1]) * s / max(L, 1))
            q = (a[0] + (c[0] - a[0]) * min(s + dash, L) / max(L, 1), a[1] + (c[1] - a[1]) * min(s + dash, L) / max(L, 1))
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col, th, cv2.LINE_AA)


def ellipse(img, centre, cov, col, k=2.0, th=1):
    """k-sigma ellipse of a 2x2 position covariance."""
    vals, vecs = np.linalg.eigh(np.asarray(cov))
    vals = np.maximum(vals, 1e-6)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    axes = (int(k * np.sqrt(vals[1])), int(k * np.sqrt(vals[0])))
    cv2.ellipse(img, (int(centre[0]), int(centre[1])), axes, ang, 0, 360, col, th, cv2.LINE_AA)


def foot(b):
    return np.array([(b[0] + b[2]) / 2, b[3]])


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


class FrameMap:
    """Maps points seen in an earlier frame into the current frame through the camera warps."""

    def __init__(self, start, warps):
        self.start = start
        self.G = [np.eye(3)]
        for A in warps[1:]:
            self.G.append(np.asarray(A) @ self.G[-1])          # G_k: start frame -> frame k

    def to(self, pts, k, t):
        pts = np.atleast_2d(pts)
        M = self.G[t - self.start] @ np.linalg.inv(self.G[k - self.start])
        p = np.c_[pts, np.ones(len(pts))] @ M.T
        return p[:, :2]


def trail(img, pts, col, th=2, dots=False):
    pts = np.asarray(pts, float)
    if len(pts) >= 2:
        cv2.polylines(img, [pts.astype(np.int32)], False, col, th, cv2.LINE_AA)
    if dots:
        for p in pts:
            cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1)
