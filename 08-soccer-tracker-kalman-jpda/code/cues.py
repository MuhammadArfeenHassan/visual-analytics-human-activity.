"""
cues.py - image cues used by the tracker: pitch region, appearance saliency, camera motion
=========================================================================================
pitch_mask      the grass region; a detection whose foot point is not on it (crowd,
                staff behind the boards) is discarded before association.
Appearance      a colour descriptor of the *salient* part of a box. A player box is
                mostly grass; the pixels that make the player recognisable are the ones
                that differ from the grass. Saliency of a pixel = how far its colour is
                from the grass colour (CIELAB distance), multiplied by a spatial prior that
                favours the shirt area (upper-middle part of the box). The descriptor is an
                HSV histogram where every pixel votes with its saliency, so grass, shadows
                and neighbours' edges count little.  d_app = Bhattacharyya distance in [0, 1].
CameraMotion    the broadcast camera pans and zooms, which a constant-velocity model of the
                players alone cannot explain. A global shift + zoom between consecutive
                frames is estimated by image registration (phase correlation) on the
                background only (detected people painted over). It is used to move the track
                states into the new frame before the Kalman prediction, and to draw past
                trajectories in the current frame.
"""
import cv2
import numpy as np


def pitch_mask(frame):
    """Largest green region with its holes (players) filled."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 40, 25), (85, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    inv = cv2.copyMakeBorder(255 - m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    cv2.floodFill(inv, None, (0, 0), 0)
    return cv2.bitwise_or(m, inv[1:-1, 1:-1])


class Appearance:
    BINS = (12, 4, 4)                       # hue, saturation, value

    def __init__(self, frame, pitch):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        sel = pitch.reshape(-1) > 0
        self.grass = np.median(lab[sel], axis=0) if sel.sum() > 100 else np.array([120, 100, 150], np.float32)
        self.lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    def saliency(self, box):
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        H, W = self.hsv.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None, None
        d = np.linalg.norm(self.lab[y1:y2, x1:x2] - self.grass, axis=2)
        colour = np.clip((d - 10) / 30.0, 0, 1)                      # 0 = grass-like, 1 = clearly not grass
        h, w = colour.shape
        yy, xx = np.mgrid[0:h, 0:w]
        prior = np.exp(-0.5 * (((xx - w / 2) / (0.3 * w)) ** 2 + ((yy - 0.35 * h) / (0.3 * h)) ** 2))
        return colour * prior, (x1, y1, x2, y2)

    def descriptor(self, box):
        s, r = self.saliency(box)
        if s is None or s.sum() < 1e-3:
            return None
        x1, y1, x2, y2 = r
        # weighted histogram (cv2.calcHist has no per-pixel weights): accumulate by hand
        hsv = self.hsv[y1:y2, x1:x2].reshape(-1, 3).astype(int)
        idx = (hsv[:, 0] * self.BINS[0] // 180) * self.BINS[1] * self.BINS[2] + \
              (hsv[:, 1] * self.BINS[1] // 256) * self.BINS[2] + (hsv[:, 2] * self.BINS[2] // 256)
        hist = np.bincount(idx, weights=s.reshape(-1), minlength=int(np.prod(self.BINS))).astype(np.float32)
        return hist / hist.sum()


def bhattacharyya(h1, h2):
    if h1 is None or h2 is None:
        return 0.5                                  # unknown appearance: neutral
    bc = np.sum(np.sqrt(h1 * h2))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


class CameraMotion:
    """Global camera motion between consecutive frames: translation + zoom, by phase
    correlation (image registration in the Fourier domain) on the background.
    Detected people are painted over with the median background grey so their own motion
    does not count; the score overlay strip at the top is ignored. The zoom is read from
    the difference of the shifts of the left/right and top/bottom halves.
    (An affine ECC fit was tried first; on this broadcast it sometimes converged to a
    wrong shear, phase correlation gave a clean, unambiguous peak.)"""

    def __init__(self, top=0.08, max_zoom=0.02):
        self.prev = None
        self.top, self.max_zoom = top, max_zoom

    def _prep(self, frame, boxes):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        y0 = int(self.top * g.shape[0])
        g = g[y0:]
        fill = float(np.median(g))
        for b in boxes:
            x1, y1, x2, y2 = int(b[0]) - 4, int(b[1]) - 4 - y0, int(b[2]) + 4, int(b[3]) + 4 - y0
            g[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = fill
        return g, y0

    @staticmethod
    def _shift(a, b):
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (dx, dy), r = cv2.phaseCorrelate(a, b, win)
        return dx, dy, r

    def estimate(self, frame, boxes):
        g, y0 = self._prep(frame, boxes)
        A = np.eye(3)
        if self.prev is not None:
            p = self.prev
            dx, dy, r = self._shift(p, g)
            H, W = g.shape
            # zoom: halves move apart (zoom in) or together (zoom out)
            lx, _, rl = self._shift(p[:, :W // 2], g[:, :W // 2])
            rx, _, rr = self._shift(p[:, W // 2:], g[:, W // 2:])
            _, ty, rt = self._shift(p[:H // 2], g[:H // 2])
            _, by, rb = self._shift(p[H // 2:], g[H // 2:])
            zs = []
            if min(rl, rr) > 0.2:
                zs.append((rx - lx) / (W / 2))
            if min(rt, rb) > 0.2:
                zs.append((by - ty) / (H / 2))
            z = float(np.clip(np.mean(zs), -self.max_zoom, self.max_zoom)) if zs else 0.0
            s = 1.0 + z
            # similarity about the image centre: x' = c + s (x - c) + d
            cx, cy = W / 2, H / 2 + y0
            A[0, 0] = A[1, 1] = s
            A[0, 2] = cx - s * cx + dx
            A[1, 2] = cy - s * cy + dy
            self.last_response = r
        self.prev = g
        return A                                                     # 3x3, previous frame -> current frame


def warp_state(x, P, A):
    """Move a Kalman state [cx, cy, w, h, vx, vy, vw, vh] by the camera warp A (prev -> current)."""
    L = A[:2, :2]
    s = np.sqrt(abs(np.linalg.det(L)))
    T = np.zeros((8, 8))
    T[0:2, 0:2] = L; T[2, 2] = s; T[3, 3] = s
    T[4:6, 4:6] = L; T[6, 6] = s; T[7, 7] = s
    x2 = T @ x
    x2[0:2] += A[:2, 2]
    return x2, T @ P @ T.T
